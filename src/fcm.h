/* Spectral (FCM-like) Stokes solver for point squirmers: C99 port of pointsq.py (PointSquirmers)
   and noslip.py (NoSlipSlab). Same Gaussian moments, same Fourier operator, same self-terms. */
#ifndef FCM_H
#define FCM_H
#include <complex.h>                /* before fftw3.h: fftw_complex is then the C99 double complex */
#include <stddef.h>
#include <fftw3.h>

/* grid as PointSquirmers.__init__; fftgood: N = next even 2^a 3^b 5^c 7^d >= L/h (h then shrinks slightly) */
void fcm_grid(double Lv[3], double hin, int fftgood, int Ns[3], double* h);

/* Triply periodic solver. L: box (Lx, Ly, Lz). h <= 0: h = sigma. P < 0: P = ceil(3.5 sigma / h).
   noslip: rigid wall at z = 0 and stress-free surface at z = Lz/2 (noslip.py); the domain is the doubled one
   and positions passed to fcm_raw() must already include the mirror images. */
typedef struct {
    double Lv[3];
    double s, h;
    int Ns[3], P;
    double self_t, self_r, self_d;
    int noslip;
    int k0fix;                       /* no-slip only: k = 0 correction um - <u_fs> instead of um (see README) */
    double t_spread, t_fft, t_wall, t_interp;   /* timings of the last fcm_raw() call (seconds) */
    /* private */
    int Nzp, Nzc;                    /* padded real length 2*(Nz/2+1), complex length Nz/2+1 */
    size_t nreal;
    double* g[4];                    /* spread grids (in-place r2c), then velocity (3) */
    fftw_plan pf, pb;
    double* kv[3];
    /* no-slip data */
    int nzh, Nyc;
    double *tor, *polh, *polw;       /* (Nx, Ny/2+1, nzh+1); polw = k * w_unit (times -i) */
    double *khx, *khy;               /* (Nx, Ny/2+1) */
    double* fbar;                    /* (2, nzh+1) */
    fftw_plan p2f, p2b;
    double* pl_r;
    fftw_complex* pl_c;
} FCM;

void fcm_init(FCM* f, const double L[3], double sigma, double h, int P, int noslip, int planMeasure, int fftgood);
void fcm_free(FCM* f);
/* n cells: X (n x 3), F (n x 3), T (n x 3), S (n x 9, row-major 3x3), q (n x 3).
   Returns the Gaussian averages U = <u> and W = <omega>/2 (n x 3 each), as PointSquirmers._raw. */
void fcm_raw(FCM* f, int n, const double* X, const double* F, const double* T, const double* S, const double* q,
             double* U, double* W);
/* the isolated-cell corrected mobilities of PointSquirmers.velocities (periodic box) */
void fcm_velocities(FCM* f, int n, const double* X, const double* e, const double* F, const double* T, double B1,
                    double B2, double* U, double* W);
/* velocity grid of the last fcm_raw() call, (3, Nx, Ny, Nz) C order (for tests); free() it */
double* fcm_grid_copy(const FCM* f);

/* Slab solver with the mirror symmetry built in: same result as FCM on the doubled domain with explicit
   mirror images (slab.py), but only the half domain 0 <= z <= H is stored and transformed (cosine
   transform for the even fields f_x, f_y, rho, u_x, u_y; sine transform for f_z, u_z), and only the real
   cells are spread and interpolated. The no-slip correction is added in (kx, ky, z) space. */
typedef struct {
    double Lv[3];                    /* doubled box */
    double s, h;
    int Ns[3], P;                    /* Ns[2] = doubled grid; the stored grid has Ns[2]/2 + 1 planes */
    double self_t, self_r, self_d;
    int noslip, k0fix, noslip_top;   /* noslip_top: no-slip lid at z = H as well (needs noslip) */
    double t_spread, t_fft, t_wall, t_interp;
    int rank, nranks;                /* same interface as FCMSlabMPI (serial build) */
    /* private */
    int nzh, nzz, Nyc, Nyp;
    size_t plane;                    /* Nx * Nyp doubles per z plane */
    double* g[4];
    fftw_plan pz_even, pz_odd, p2f, p2b;
    double* kv[3];
    double* fbar;
} FCMSlab;

/* L = (Lx, Ly, 2H), the doubled box, exactly as given to PointSquirmers / NoSlipSlab in slab.py */
void fcm_slab_init(FCMSlab* f, const double L[3], double sigma, double h, int P, int noslip, int planMeasure,
                   int fftgood);
void fcm_slab_free(FCMSlab* f);
/* n real cells (images implied): same output as fcm_raw on [cells; images] restricted to the cells */
void fcm_slab_raw(FCMSlab* f, int n, const double* X, const double* F, const double* T, const double* S,
                  const double* q, double* U, double* W);
/* (3, Nx, Ny, nzh+1) velocity on the half domain; free() it */
double* fcm_slab_grid_copy(const FCMSlab* f);

#endif

#include "fcm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fcm_kernels.h"
#include "util.h"
#include "wall.h"

// grid exactly as PointSquirmers.__init__; fftgood rounds N up to an even 2^a 3^b 5^c 7^d
static int smooth7(int n) {
    static const int primes[4] = {2, 3, 5, 7};
    for (int k = 0; k < 4; k++) while (n % primes[k] == 0) n /= primes[k];
    return n == 1;
}
void fcm_grid(double Lv[3], double hin, int fftgood, int Ns[3], double* h) {
    double hh[3];
    for (int d = 0; d < 3; d++) {
        if (!(Lv[d] > 0) || !(hin > 0)) fcm_error("box size and grid spacing must be > 0");
        Ns[d] = (int)ceil(Lv[d] / hin);
        Ns[d] += Ns[d] % 2;
        if (fftgood) while (!smooth7(Ns[d])) Ns[d] += 2;
        hh[d] = Lv[d] / Ns[d];
    }
    double mx = dmax(dmax(hh[0], hh[1]), hh[2]), mn = dmin(dmin(hh[0], hh[1]), hh[2]);
    double mean = (hh[0] + hh[1] + hh[2]) / 3.0;
    if (mx - mn > 1e-3 * mean) {
        for (int d = 0; d < 3; d++) { hh[d] = mx; Lv[d] = mx * Ns[d]; }
    }
    *h = hh[0];
}

static double* alloc_real(size_t n) {
    double* p = fftw_alloc_real(n ? n : 1);
    if (!p) fcm_error("out of memory (FFTW array of %zu doubles)", n);
    return p;
}

static fftw_plan check_plan(fftw_plan p) {
    if (!p) fcm_error("FFTW planning failed");
    return p;
}

// wavenumbers of numpy's fftfreq (n even), times 2 pi
static double* wavenumbers(int n, double h) {
    double* k = (double*)xmalloc(sizeof(double) * (size_t)n);
    double val = 1.0 / (n * h);
    for (int m = 0; m < n; m++) {
        int f = m < n / 2 ? m : m - n;
        k[m] = (2 * M_PI) * (f * val);
    }
    return k;
}

// Richardson extrapolation of the self-terms from two periodic cubes, a(L) = a_inf + c / L^p
static double ext(double a1, double a2, double p, const double L[2]) {
    return (a2 * pow(L[1], p) - a1 * pow(L[0], p)) / (pow(L[1], p) - pow(L[0], p));
}

static void setup_noslip(FCM* f, int planMeasure);
static void calibrate_self(FCM* f);
static void calibrate_cubes(FCM* f, int planMeasure);

void fcm_init(FCM* f, const double L[3], double sigma, double h_in, int P_in, int noslip, int planMeasure, int fftgood) {
    static const FCM zero;
    *f = zero;
    for (int d = 0; d < 3; d++) f->Lv[d] = L[d];
    f->s = sigma;
    f->noslip = noslip;
    fcm_grid(f->Lv, h_in > 0 ? h_in : sigma, fftgood, f->Ns, &f->h);
    f->P = P_in < 0 ? (int)ceil(3.5 * sigma / f->h) : P_in;
    if (2 * f->P + 1 > FCM_MAXW) fcm_error("stencil P = %d is too wide (at most %d)", f->P, (FCM_MAXW - 1) / 2);
    f->Nzc = f->Ns[2] / 2 + 1; f->Nzp = 2 * f->Nzc;
    f->nreal = (size_t)f->Ns[0] * f->Ns[1] * f->Nzp;
    for (int c = 0; c < 4; c++) f->g[c] = alloc_real(f->nreal);
    for (int d = 0; d < 3; d++) f->kv[d] = wavenumbers(f->Ns[d], f->h);
    unsigned flag = planMeasure ? FFTW_MEASURE : FFTW_ESTIMATE;
    f->pf = check_plan(fftw_plan_dft_r2c_3d(f->Ns[0], f->Ns[1], f->Ns[2], f->g[0], (fftw_complex*)f->g[0], flag));
    f->pb = check_plan(fftw_plan_dft_c2r_3d(f->Ns[0], f->Ns[1], f->Ns[2], (fftw_complex*)f->g[0], f->g[0], flag));
    if (noslip) { setup_noslip(f, planMeasure); calibrate_cubes(f, planMeasure); }
    else calibrate_self(f);
}

void fcm_free(FCM* f) {
    for (int c = 0; c < 4; c++) fftw_free(f->g[c]);
    fftw_destroy_plan(f->pf); fftw_destroy_plan(f->pb);
    if (f->p2f) fftw_destroy_plan(f->p2f);
    if (f->p2b) fftw_destroy_plan(f->p2b);
    if (f->pl_r) fftw_free(f->pl_r);
    if (f->pl_c) fftw_free(f->pl_c);
    for (int d = 0; d < 3; d++) free(f->kv[d]);
    free(f->tor); free(f->polh); free(f->polw); free(f->khx); free(f->khy); free(f->fbar);
}

// ---------------------------------------------------------------- spreading
static void fcm_deposit(FCM* f, int p, const double* Xm, const double* F, const double* T, const double* S,
                        const double* q, double cc) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], W = 2 * f->P + 1, Nzp = f->Nzp;
    int ix[FCM_MAXW], iy[FCM_MAXW], iz[FCM_MAXW];
    double wx[FCM_MAXW], wy[FCM_MAXW], wz[FCM_MAXW], dx[FCM_MAXW], dy[FCM_MAXW], dz[FCM_MAXW];
    weights(Xm[3 * p], f->h, f->s, f->P, Nx, ix, wx, dx);
    weights(Xm[3 * p + 1], f->h, f->s, f->P, Ny, iy, wy, dy);
    weights(Xm[3 * p + 2], f->h, f->s, f->P, Nz, iz, wz, dz);
    const double* fp = F + 3 * p; const double* t = T + 3 * p; const double* Sp = S + 9 * p; const double* qq = q + 3 * p;
    // coefficients of (D, g0, g1, g2) for the 4 fields
    const double A[4][4] = {
        {fp[0], Sp[0], Sp[1] + 0.5 * t[2], Sp[2] - 0.5 * t[1]},
        {fp[1], Sp[3] - 0.5 * t[2], Sp[4], Sp[5] + 0.5 * t[0]},
        {fp[2], Sp[6] + 0.5 * t[1], Sp[7] - 0.5 * t[0], Sp[8]},
        {0.0, qq[0], qq[1], qq[2]}};
    for (int a = 0; a < W; a++)
        for (int b = 0; b < W; b++) {
            double wxy = cc * wx[a] * wy[b], dxy = cc * dx[a] * wy[b], wdy = cc * wx[a] * dy[b];
            double al[4], be[4];
            for (int c = 0; c < 4; c++) { al[c] = A[c][0] * wxy + A[c][1] * dxy + A[c][2] * wdy; be[c] = A[c][3] * wxy; }
            size_t base = ((size_t)ix[a] * Ny + iy[b]) * Nzp;
            for (int c = 0; c < 4; c++) {
                double* gp = f->g[c] + base;
                for (int k = 0; k < W; k++) gp[iz[k]] += al[c] * wz[k] + be[c] * dz[k];
            }
        }
}

static void fcm_spread(FCM* f, int n, const double* Xm, const double* F, const double* T, const double* S,
                       const double* q) {
    const int Nx = f->Ns[0], W = 2 * f->P + 1, Nzp = f->Nzp;
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)f->Ns[0] * f->Ns[1]; i++)
        for (int c = 0; c < 4; c++) memset(f->g[c] + i * Nzp, 0, sizeof(double) * Nzp);
    const double cc = 1.0 / pow(2 * M_PI * f->s * f->s, 1.5);
    // colour particles by x-block of width 2P+1: blocks of the same parity never touch the same grid points
    int nb = imax(1, Nx / W);                   // blocks of >= W cells
    int* bof = (int*)xmalloc(sizeof(int) * (size_t)n);
    int* start = (int*)xmalloc(sizeof(int) * ((size_t)nb + 1));
    int* blk = (int*)xmalloc(sizeof(int) * (size_t)n);
    for (int p = 0; p < n; p++) {
        long i0 = pymodi((long)floor(Xm[3 * p] / f->h), Nx);
        bof[p] = imin(nb - 1, (int)(i0 / W));
    }
    group_by_block(n, bof, nb, start, blk);
    if (nb < 3) {
        for (int b = 0; b < nb; b++)
            for (int m = start[b]; m < start[b + 1]; m++) fcm_deposit(f, blk[m], Xm, F, T, S, q, cc);
    } else {
        // phases: even blocks, odd blocks, and (if nb is odd) the last block alone, since it touches block 0
        int last = (nb % 2) ? nb - 1 : -1;
        int* list = (int*)xmalloc(sizeof(int) * (size_t)nb);
        for (int ph = 0; ph < 3; ph++) {
            int nl = 0;
            if (ph < 2) { for (int b = ph; b < nb; b += 2) if (b != last) list[nl++] = b; }
            else if (last >= 0) list[nl++] = last;
            #pragma omp parallel for schedule(dynamic, 1)
            for (int m = 0; m < nl; m++)
                for (int k = start[list[m]]; k < start[list[m] + 1]; k++) fcm_deposit(f, blk[k], Xm, F, T, S, q, cc);
        }
        free(list);
    }
    free(bof); free(start); free(blk);
}

// ---------------------------------------------------------------- Fourier-space Stokes solve
static void fcm_fourier(FCM* f) {
    for (int c = 0; c < 4; c++) fftw_execute_dft_r2c(f->pf, f->g[c], (fftw_complex*)f->g[c]);
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], Nzc = f->Nzc;
    const double norm = 1.0 / ((double)Nx * Ny * Nz);
    double complex* G[4];
    for (int c = 0; c < 4; c++) G[c] = (double complex*)f->g[c];
    const double *kx_ = f->kv[0], *ky_ = f->kv[1], *kz_ = f->kv[2];
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Nx; i++)
        for (int j = 0; j < Ny; j++)
            for (int l = 0; l < Nzc; l++) {
                size_t id = ((size_t)i * Ny + j) * Nzc + l;
                double complex f0 = G[0][id], f1 = G[1][id], f2 = G[2][id], rh = G[3][id];
                if (i == 0 && j == 0 && l == 0) { G[0][id] = G[1][id] = G[2][id] = 0.0; continue; }
                double kx = kx_[i], ky = ky_[j], kz = kz_[l];
                double k2 = kx * kx + ky * ky + kz * kz;
                double complex u[3];
                stokes_op(kx, ky, kz, k2, f0, f1, f2, rh, u);
                int nx = (i == Nx / 2), ny = (j == Ny / 2), nz = (l == Nz / 2);
                if (nx || ny || nz) {
                    // Nyquist planes: numpy takes real(ifftn(.)), i.e. the Hermitian part of the operator,
                    // which is the average of the operator at k and at k with its Nyquist components flipped
                    double complex v[3];
                    stokes_op(nx ? -kx : kx, ny ? -ky : ky, nz ? -kz : kz, k2, f0, f1, f2, rh, v);
                    for (int c = 0; c < 3; c++) u[c] = 0.5 * (u[c] + v[c]);
                }
                for (int c = 0; c < 3; c++) G[c][id] = u[c] * norm;
            }
    for (int c = 0; c < 3; c++) fftw_execute_dft_c2r(f->pb, (fftw_complex*)f->g[c], f->g[c]);
}

// ---------------------------------------------------------------- no-slip wall (noslip.py)
static void setup_noslip(FCM* f, int planMeasure) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2];
    const double H = f->Lv[2] / 2, h = f->h;
    f->nzh = Nz / 2; f->Nyc = Ny / 2 + 1;
    const int nzh = f->nzh, Nyc = f->Nyc;
    const size_t nk = (size_t)Nx * Nyc, nzz = nzh + 1;
    f->tor = (double*)xcalloc(nk * nzz, sizeof(double));
    f->polh = (double*)xcalloc(nk * nzz, sizeof(double));
    f->polw = (double*)xcalloc(nk * nzz, sizeof(double));
    f->khx = (double*)xcalloc(nk, sizeof(double));
    f->khy = (double*)xcalloc(nk, sizeof(double));
    double *tor = f->tor, *polh = f->polh, *polw = f->polw, *khx = f->khx, *khy = f->khy;
    const double *kx_ = f->kv[0], *ky_ = f->kv[1];
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Nx; i++)
        for (int j = 0; j < Nyc; j++) {
            size_t id = (size_t)i * Nyc + j;
            double KX = kx_[i], KY = ky_[j];
            double k = sqrt(KX * KX + KY * KY);
            int k0 = (k == 0);
            double ks = k0 ? 1.0 : k;
            khx[id] = KX / ks; khy[id] = KY / ks;
            double eH = exp(-ks * H);
            double M[4][4] = {
                {1, 0, eH, H * eH},
                {-ks, 1, ks * eH, -(1 - ks * H) * eH},
                {eH, H * eH, 1, 0},
                {ks * ks * eH, (-2 * ks + ks * ks * H) * eH, ks * ks, -2 * ks}};
            double c[4] = {0, 1, 0, 0};
            wall_solve4(M, c);
            for (int m = 0; m <= nzh; m++) {
                double z = m * h, sz = H - z;
                double e1 = exp(-ks * z), e3 = exp(-ks * sz);
                size_t q = id * nzz + m;
                if (k0) { tor[q] = 1.0; polh[q] = 0; polw[q] = 0; continue; }
                tor[q] = (exp(-ks * z) + exp(-ks * (2 * H - z))) / (1 + exp(-2 * ks * H));
                double w = c[0] * e1 + c[1] * z * e1 + c[2] * e3 + c[3] * sz * e3;
                double dw = c[0] * (-ks * e1) + c[1] * ((1 - ks * z) * e1) + c[2] * (ks * e3) + c[3] * (-(1 - ks * sz) * e3);
                polw[q] = ks * w;      // pol_w = -i * ks * w_unit
                polh[q] = dw;
            }
        }
    f->fbar = (double*)xcalloc(2 * nzz, sizeof(double));
    f->pl_r = alloc_real((size_t)Nx * Ny);
    f->pl_c = fftw_alloc_complex(nk);
    if (!f->pl_c) fcm_error("out of memory (FFTW array of %zu complex)", nk);
    unsigned flag = planMeasure ? FFTW_MEASURE : FFTW_ESTIMATE;
#ifdef _OPENMP
    fftw_plan_with_nthreads(1);
#endif
    f->p2f = check_plan(fftw_plan_dft_r2c_2d(Nx, Ny, f->pl_r, f->pl_c, flag));
    f->p2b = check_plan(fftw_plan_dft_c2r_2d(Nx, Ny, f->pl_c, f->pl_r, flag));
#ifdef _OPENMP
    fftw_plan_with_nthreads(omp_get_max_threads());
#endif
}

static void fcm_wall_correction(FCM* f) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], nzh = f->nzh, Nyc = f->Nyc, Nzp = f->Nzp;
    const size_t nk = (size_t)Nx * Nyc, nzz = nzh + 1, npl = (size_t)Nx * Ny;
    const double hh = f->h;
    // tangential velocity at the wall, 2D FFT of -u(z = 0)
    double complex* B = (double complex*)xmalloc(sizeof(double complex) * 2 * nk);
    for (int c = 0; c < 2; c++) {
        for (int i = 0; i < Nx; i++)
            for (int j = 0; j < Ny; j++) f->pl_r[(size_t)i * Ny + j] = -f->g[c][((size_t)i * Ny + j) * Nzp];
        fftw_execute_dft_r2c(f->p2f, f->pl_r, f->pl_c);
        memcpy(&B[c * nk], f->pl_c, sizeof(fftw_complex) * nk);
    }
    // k = 0: mean shear flow mu u'' = -fbar, u(0) = 0, u'(H) = 0 (trapezoidal integrals, as noslip.py)
    double* um = (double*)xcalloc(2 * nzz, sizeof(double));
    double* cum = (double*)xmalloc(sizeof(double) * nzz);
    double* du = (double*)xmalloc(sizeof(double) * nzz);
    for (int c = 0; c < 2; c++) {
        const double* fb = &f->fbar[c * nzz];
        cum[0] = 0.0;
        for (size_t m = 1; m < nzz; m++) cum[m] = cum[m - 1] + 0.5 * (fb[m] + fb[m - 1]) * hh;
        for (size_t m = 0; m < nzz; m++) du[m] = cum[nzz - 1] - cum[m];
        for (size_t m = 1; m < nzz; m++) um[c * nzz + m] = um[c * nzz + m - 1] + 0.5 * (du[m] + du[m - 1]) * hh;
    }
    free(cum); free(du);
    if (f->k0fix) {      // replace (not add to) the free-slip horizontal mean flow
        for (int c = 0; c < 2; c++)
            for (size_t m = 0; m < nzz; m++) {
                double sm = 0;
                for (int i = 0; i < Nx; i++) for (int j = 0; j < Ny; j++) sm += f->g[c][((size_t)i * Ny + j) * Nzp + m];
                um[c * nzz + m] -= sm / npl;
            }
    }
    const double norm = 1.0 / (double)npl;
    const double *khx = f->khx, *khy = f->khy, *polh = f->polh, *tor = f->tor, *polw = f->polw;
    #pragma omp parallel
    {
        fftw_complex* bc = fftw_alloc_complex(nk);
        double* br = fftw_alloc_real(npl);
        if (!bc || !br) fcm_error("out of memory (wall correction)");
        double complex* C = (double complex*)bc;
        #pragma omp for schedule(dynamic, 1)
        for (int m = 0; m <= nzh; m++) {
            for (int comp = 0; comp < 3; comp++) {
                for (int i = 0; i < Nx; i++)
                    for (int j = 0; j < Nyc; j++) {
                        size_t id = (size_t)i * Nyc + j, q = id * nzz + m;
                        double complex b0 = B[id], b1 = B[nk + id], v;
                        if (i == 0 && j == 0) { v = comp < 2 ? (double complex)(um[comp * nzz + m] * npl) : 0.0; C[id] = v * norm; continue; }
                        int nx = (i == Nx / 2), ny = (j == Ny / 2);
                        double cxy = (nx == ny) ? 1.0 : 0.0;          // Hermitian part on Nyquist lines
                        double ax = khx[id], ay = khy[id], ph = polh[q], tt = tor[q];
                        if (comp == 0) v = b0 * (ax * ax * ph + ay * ay * tt) + cxy * b1 * (ax * ay * (ph - tt));
                        else if (comp == 1) v = cxy * b0 * (ax * ay * (ph - tt)) + b1 * (ay * ay * ph + ax * ax * tt);
                        else v = -I * polw[q] * ((nx ? 0.0 : ax) * b0 + (ny ? 0.0 : ay) * b1);
                        C[id] = v * norm;
                    }
                fftw_execute_dft_c2r(f->p2b, bc, br);
                double sgn = comp == 2 ? -1.0 : 1.0;
                double* u = f->g[comp];
                for (int i = 0; i < Nx; i++)
                    for (int j = 0; j < Ny; j++) {
                        double v = br[(size_t)i * Ny + j];
                        size_t base = ((size_t)i * Ny + j) * Nzp;
                        u[base + m] += v;
                        if (m >= 1 && m <= nzh - 1) u[base + (Nz - m)] += sgn * v;   // mirror below the wall
                    }
            }
        }
        fftw_free(bc); fftw_free(br);
    }
    free(B); free(um);
}

// ---------------------------------------------------------------- interpolation
static void fcm_interp(FCM* f, int n, const double* Xm, double* U, double* Wo) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], W = 2 * f->P + 1, Nzp = f->Nzp;
    const double cc = f->h * f->h * f->h / pow(2 * M_PI * f->s * f->s, 1.5);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < n; p++) {
        int ix[FCM_MAXW], iy[FCM_MAXW], iz[FCM_MAXW];
        double wx[FCM_MAXW], wy[FCM_MAXW], wz[FCM_MAXW], dx[FCM_MAXW], dy[FCM_MAXW], dz[FCM_MAXW];
        weights(Xm[3 * p], f->h, f->s, f->P, Nx, ix, wx, dx);
        weights(Xm[3 * p + 1], f->h, f->s, f->P, Ny, iy, wy, dy);
        weights(Xm[3 * p + 2], f->h, f->s, f->P, Nz, iz, wz, dz);
        double u[3] = {0, 0, 0}, w[3] = {0, 0, 0};
        for (int a = 0; a < W; a++)
            for (int b = 0; b < W; b++) {
                size_t base = ((size_t)ix[a] * Ny + iy[b]) * Nzp;
                double Su[3] = {0, 0, 0}, Sd[3] = {0, 0, 0};
                for (int c = 0; c < 3; c++) {
                    const double* gp = f->g[c] + base;
                    double su = 0, sd = 0;
                    for (int k = 0; k < W; k++) { double v = gp[iz[k]]; su += v * wz[k]; sd += v * dz[k]; }
                    Su[c] = su; Sd[c] = sd;
                }
                double wxy = cc * wx[a] * wy[b], dxy = cc * dx[a] * wy[b], wdy = cc * wx[a] * dy[b];
                for (int c = 0; c < 3; c++) u[c] += wxy * Su[c];
                w[0] += wxy * Sd[1] - wdy * Su[2];
                w[1] += dxy * Su[2] - wxy * Sd[0];
                w[2] += wdy * Su[0] - dxy * Su[1];
            }
        for (int c = 0; c < 3; c++) { U[3 * p + c] = u[c]; Wo[3 * p + c] = 0.5 * w[c]; }
    }
}

void fcm_raw(FCM* f, int n, const double* X, const double* F, const double* T, const double* S, const double* q,
             double* U, double* W) {
    double* Xm = (double*)xmalloc(sizeof(double) * 3 * (size_t)n);
    for (int p = 0; p < n; p++) for (int d = 0; d < 3; d++) Xm[3 * p + d] = pymod(X[3 * p + d], f->Lv[d]);
    double t0 = fcm_wtime();
    fcm_spread(f, n, Xm, F, T, S, q);
    if (f->noslip) {   // horizontal mean force density per plane (k = 0 shear flow)
        const size_t nzz = f->nzh + 1, nij = (size_t)f->Ns[0] * f->Ns[1];
        const double npl = (double)f->Ns[0] * f->Ns[1];
        for (int c = 0; c < 2; c++) {
            const double* gc = f->g[c];
            double* fb = f->fbar + c * nzz;
            const int Nzp = f->Nzp;
            #pragma omp parallel for schedule(static)
            for (long m = 0; m < (long)nzz; m++) {
                double sm = 0;
                for (size_t ij = 0; ij < nij; ij++) sm += gc[ij * Nzp + m];
                fb[m] = sm / npl;
            }
        }
    }
    double t1 = fcm_wtime();
    fcm_fourier(f);
    double t2 = fcm_wtime();
    if (f->noslip) fcm_wall_correction(f);
    double t3 = fcm_wtime();
    fcm_interp(f, n, Xm, U, W);
    double t4 = fcm_wtime();
    f->t_spread = t1 - t0; f->t_fft = t2 - t1; f->t_wall = t3 - t2; f->t_interp = t4 - t3;
    free(Xm);
}

static void calibrate_self(FCM* f) {
    double X[3] = {f->Lv[0] / 2 + 0.123, f->Lv[1] / 2 + 0.123, f->Lv[2] / 2 + 0.123};
    double Z[3] = {0, 0, 0}, S0[9] = {0}, ez[3] = {0, 0, 1.0}, U[3], W[3];
    fcm_raw(f, 1, X, ez, Z, S0, Z, U, W); f->self_t = U[2];
    fcm_raw(f, 1, X, Z, ez, S0, Z, U, W); f->self_r = W[2];
    fcm_raw(f, 1, X, Z, Z, S0, ez, U, W); f->self_d = U[2];
}

static void calibrate_cubes(FCM* f, int planMeasure) {
    double L[2], t[2], r[2], d[2];
    const int ns[2] = {40, 80};
    for (int m = 0; m < 2; m++) {
        double Lc = ns[m] * f->h;
        double Lv[3] = {Lc, Lc, Lc};
        FCM c;
        fcm_init(&c, Lv, f->s, f->h, -1, 0, planMeasure, 0);
        L[m] = Lc; t[m] = c.self_t; r[m] = c.self_r; d[m] = c.self_d;
        fcm_free(&c);
    }
    f->self_t = ext(t[0], t[1], 1, L); f->self_r = ext(r[0], r[1], 3, L); f->self_d = ext(d[0], d[1], 3, L);
}

void fcm_velocities(FCM* f, int n, const double* X, const double* e, const double* F, const double* T, double B1,
                    double B2, double* U, double* W) {
    double* S = (double*)xmalloc(sizeof(double) * 9 * (size_t)n);
    double* q = (double*)xmalloc(sizeof(double) * 3 * (size_t)n);
    for (int p = 0; p < n; p++) {
        for (int i = 0; i < 3; i++) {
            q[3 * p + i] = (B1 / 3.0) * e[3 * p + i];
            for (int j = 0; j < 3; j++) S[9 * p + 3 * i + j] = 4 * M_PI * B2 * (e[3 * p + i] * e[3 * p + j] - (i == j ? 1.0 / 3 : 0.0));
        }
    }
    fcm_raw(f, n, X, F, T, S, q, U, W);
    for (int p = 0; p < n; p++)
        for (int i = 0; i < 3; i++) {
            U[3 * p + i] += (1 / (6 * M_PI) - f->self_t) * F[3 * p + i] + (2 * B1 / 3) * e[3 * p + i] - f->self_d * q[3 * p + i];
            W[3 * p + i] += (1 / (8 * M_PI) - f->self_r) * T[3 * p + i];
        }
    free(S); free(q);
}

double* fcm_grid_copy(const FCM* f) {
    double* out = (double*)xmalloc(sizeof(double) * 3 * (size_t)f->Ns[0] * f->Ns[1] * f->Ns[2]);
    size_t m = 0;
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < f->Ns[0]; i++)
            for (int j = 0; j < f->Ns[1]; j++)
                for (int k = 0; k < f->Ns[2]; k++) out[m++] = f->g[c][((size_t)i * f->Ns[1] + j) * f->Nzp + k];
    return out;
}

// ================================================================ FCMSlab: half domain, cosine/sine transform in z
void fcm_slab_init(FCMSlab* f, const double L[3], double sigma, double h_in, int P_in, int noslip, int planMeasure,
                   int fftgood) {
    static const FCMSlab zero;
    *f = zero;
    for (int d = 0; d < 3; d++) f->Lv[d] = L[d];
    f->s = sigma;
    f->noslip = noslip;
    f->nranks = 1;
    // grid exactly as PointSquirmers.__init__ on the doubled box
    fcm_grid(f->Lv, h_in > 0 ? h_in : sigma, fftgood, f->Ns, &f->h);
    f->P = P_in < 0 ? (int)ceil(3.5 * sigma / f->h) : P_in;
    if (2 * f->P + 1 > FCM_MAXW) fcm_error("stencil P = %d is too wide (at most %d)", f->P, (FCM_MAXW - 1) / 2);
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2];
    f->nzh = Nz / 2; f->nzz = f->nzh + 1; f->Nyc = Ny / 2 + 1; f->Nyp = 2 * f->Nyc;
    if (f->nzh < 3) fcm_error("FCMSlab: grid too small in z");
    const int nzh = f->nzh, nzz = f->nzz;
    f->plane = (size_t)Nx * f->Nyp;
    const size_t plane = f->plane;
    for (int c = 0; c < 4; c++) { f->g[c] = alloc_real(plane * nzz); memset(f->g[c], 0, sizeof(double) * plane * nzz); }
    for (int d = 0; d < 3; d++) f->kv[d] = wavenumbers(f->Ns[d], f->h);
    unsigned flag = planMeasure ? FFTW_MEASURE : FFTW_ESTIMATE;
    fftw_r2r_kind ke = FFTW_REDFT00, ko = FFTW_RODFT00;
    int nze = nzz, nzo = nzh - 1, howmany = (int)plane, st = (int)plane;
    f->pz_even = check_plan(fftw_plan_many_r2r(1, &nze, howmany, f->g[0], NULL, st, 1, f->g[0], NULL, st, 1, &ke, flag));
    f->pz_odd = check_plan(fftw_plan_many_r2r(1, &nzo, howmany, f->g[2] + plane, NULL, st, 1, f->g[2] + plane, NULL, st, 1,
                                              &ko, flag));
    int n2[2] = {Nx, Ny}, ie[2] = {Nx, f->Nyp}, oe[2] = {Nx, f->Nyc};
    f->p2f = check_plan(fftw_plan_many_dft_r2c(2, n2, nzz, f->g[0], ie, 1, (int)plane, (fftw_complex*)f->g[0], oe, 1,
                                               (int)(plane / 2), flag));
    f->p2b = check_plan(fftw_plan_many_dft_c2r(2, n2, nzz, (fftw_complex*)f->g[0], oe, 1, (int)(plane / 2), f->g[0], ie, 1,
                                               (int)plane, flag));
    for (int c = 0; c < 4; c++) memset(f->g[c], 0, sizeof(double) * plane * nzz);
    if (noslip) {
        f->fbar = (double*)xcalloc(2 * (size_t)nzz, sizeof(double));
        // self-terms from 40- and 80-cell periodic cubes, extrapolated (NoSlipSlab._calibrate)
        double Lc[2], t[2], r[2], d[2];
        const int ns[2] = {40, 80};
        for (int m = 0; m < 2; m++) {
            double Lm = ns[m] * f->h;
            double Lv[3] = {Lm, Lm, Lm};
            FCM c;
            fcm_init(&c, Lv, f->s, f->h, -1, 0, planMeasure, 0);
            Lc[m] = Lm; t[m] = c.self_t; r[m] = c.self_r; d[m] = c.self_d;
            fcm_free(&c);
        }
        f->self_t = ext(t[0], t[1], 1, Lc); f->self_r = ext(r[0], r[1], 3, Lc); f->self_d = ext(d[0], d[1], 3, Lc);
    } else {
        // free-slip slab: PointSquirmers._calibrate, one cell without image in the doubled periodic box
        FCM c;
        fcm_init(&c, L, sigma, h_in, P_in, 0, 0, fftgood);
        f->self_t = c.self_t; f->self_r = c.self_r; f->self_d = c.self_d;
        fcm_free(&c);
    }
}

void fcm_slab_free(FCMSlab* f) {
    for (int c = 0; c < 4; c++) fftw_free(f->g[c]);
    fftw_destroy_plan(f->pz_even); fftw_destroy_plan(f->pz_odd); fftw_destroy_plan(f->p2f); fftw_destroy_plan(f->p2b);
    for (int d = 0; d < 3; d++) free(f->kv[d]);
    free(f->fbar);
}

// within a block, visit the cells in grid order (z plane, then x, then y) so their stencils share cache lines
static long slab_key(const FCMSlab* f, const double* Xm, int p) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2];
    long iz0 = pymodi((long)floor(Xm[3 * p + 2] / f->h), Nz); if (iz0 > f->nzh) iz0 = Nz - iz0;
    return (iz0 * Nx + pymodi((long)floor(Xm[3 * p] / f->h), Nx)) * Ny + pymodi((long)floor(Xm[3 * p + 1] / f->h), Ny);
}

static void slab_deposit(FCMSlab* f, int p, const double* Xm, const double* F, const double* T, const double* S,
                         const double* q, double cc) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], W = 2 * f->P + 1, nzh = f->nzh, Nyp = f->Nyp;
    int ix[FCM_MAXW], iy[FCM_MAXW], iz[FCM_MAXW];
    double wx[FCM_MAXW], wy[FCM_MAXW], wz[FCM_MAXW], dx[FCM_MAXW], dy[FCM_MAXW], dz[FCM_MAXW];
    weights(Xm[3 * p], f->h, f->s, f->P, Nx, ix, wx, dx);
    weights(Xm[3 * p + 1], f->h, f->s, f->P, Ny, iy, wy, dy);
    weights(Xm[3 * p + 2], f->h, f->s, f->P, Nz, iz, wz, dz);
    const double* fp = F + 3 * p; const double* t = T + 3 * p; const double* Sp = S + 9 * p; const double* qq = q + 3 * p;
    const double A[4][4] = {
        {fp[0], Sp[0], Sp[1] + 0.5 * t[2], Sp[2] - 0.5 * t[1]},
        {fp[1], Sp[3] - 0.5 * t[2], Sp[4], Sp[5] + 0.5 * t[0]},
        {fp[2], Sp[6] + 0.5 * t[1], Sp[7] - 0.5 * t[0], Sp[8]},
        {0.0, qq[0], qq[1], qq[2]}};
    for (int k = 0; k < W; k++) {
        int j = iz[k];
        int pl = j <= nzh ? j : Nz - j;
        double mult[4];
        for (int c = 0; c < 4; c++) mult[c] = (j <= nzh ? 1.0 : 0.0) + (((Nz - j) % Nz) <= nzh ? SIGMA_Z[c] : 0.0);
        for (int a = 0; a < W; a++) {
            double al[4], be[4];
            for (int c = 0; c < 4; c++) {
                al[c] = mult[c] * cc * (wz[k] * (A[c][0] * wx[a] + A[c][1] * dx[a]) + dz[k] * A[c][3] * wx[a]);
                be[c] = mult[c] * cc * wz[k] * A[c][2] * wx[a];
            }
            size_t row = ((size_t)pl * Nx + ix[a]) * Nyp;
            for (int c = 0; c < 4; c++) {
                if (mult[c] == 0.0) continue;
                double* gp = f->g[c] + row;
                for (int b = 0; b < W; b++) gp[iy[b]] += al[c] * wy[b] + be[c] * dy[b];
            }
        }
    }
}

static void slab_spread(FCMSlab* f, int n, const double* Xm, const double* F, const double* T, const double* S,
                        const double* q) {
    const int Nx = f->Ns[0], W = 2 * f->P + 1, nzz = f->nzz;
    const size_t plane = f->plane;
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < nzz; m++)
        for (int c = 0; c < 4; c++) memset(f->g[c] + (size_t)m * plane, 0, sizeof(double) * plane);
    const double cc = 1.0 / pow(2 * M_PI * f->s * f->s, 1.5);
    int nb = imax(1, Nx / W);
    int* bof = (int*)xmalloc(sizeof(int) * (size_t)n);
    int* start = (int*)xmalloc(sizeof(int) * ((size_t)nb + 1));
    int* blk = (int*)xmalloc(sizeof(int) * (size_t)n);
    for (int p = 0; p < n; p++) {
        long i0 = pymodi((long)floor(Xm[3 * p] / f->h), Nx);
        bof[p] = imin(nb - 1, (int)(i0 / W));
    }
    group_by_block(n, bof, nb, start, blk);
    KeyIdx* kp = (KeyIdx*)xmalloc(sizeof(KeyIdx) * (size_t)n);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < nb; b++) {
        for (int m = start[b]; m < start[b + 1]; m++) { kp[m].key = slab_key(f, Xm, blk[m]); kp[m].p = blk[m]; }
        qsort(kp + start[b], (size_t)(start[b + 1] - start[b]), sizeof(KeyIdx), cmp_keyidx);
        for (int m = start[b]; m < start[b + 1]; m++) blk[m] = kp[m].p;
    }
    free(kp);
    if (nb < 3) {
        for (int b = 0; b < nb; b++)
            for (int m = start[b]; m < start[b + 1]; m++) slab_deposit(f, blk[m], Xm, F, T, S, q, cc);
    } else {
        int last = (nb % 2) ? nb - 1 : -1;
        int* list = (int*)xmalloc(sizeof(int) * (size_t)nb);
        for (int ph = 0; ph < 3; ph++) {
            int nl = 0;
            if (ph < 2) { for (int b = ph; b < nb; b += 2) if (b != last) list[nl++] = b; }
            else if (last >= 0) list[nl++] = last;
            #pragma omp parallel for schedule(dynamic, 1)
            for (int m = 0; m < nl; m++)
                for (int k = start[list[m]]; k < start[list[m] + 1]; k++) slab_deposit(f, blk[k], Xm, F, T, S, q, cc);
        }
        free(list);
    }
    free(bof); free(start); free(blk);
}

static void slab_solve(FCMSlab* f) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], nzh = f->nzh, Nyc = f->Nyc;
    const size_t nk = (size_t)Nx * Nyc, plane = f->plane;
    static const int even[3] = {0, 1, 3};
    double t0 = fcm_wtime();
    for (int c = 0; c < 3; c++) fftw_execute_r2r(f->pz_even, f->g[even[c]], f->g[even[c]]);
    fftw_execute_r2r(f->pz_odd, f->g[2] + plane, f->g[2] + plane);
    for (int c = 0; c < 4; c++) fftw_execute_dft_r2c(f->p2f, f->g[c], (fftw_complex*)f->g[c]);
    double t1 = fcm_wtime();
    double complex* G[4];
    for (int c = 0; c < 4; c++) G[c] = (double complex*)f->g[c];
    const double norm = 1.0 / ((double)Nx * Ny * Nz);
    const double *kx_ = f->kv[0], *ky_ = f->kv[1], *kz_ = f->kv[2];
    #pragma omp parallel for collapse(2) schedule(static)
    for (int l = 0; l <= nzh; l++)
        for (int i = 0; i < Nx; i++) {
            double kz = kz_[l], kx = kx_[i];
            int oddok = (l >= 1 && l <= nzh - 1);
            int nx = (i == Nx / 2), nz = (l == nzh);
            for (int j = 0; j < Nyc; j++) {
                size_t id = (size_t)l * nk + (size_t)i * Nyc + j;
                if (l == 0 && i == 0 && j == 0) { G[0][id] = G[1][id] = G[2][id] = 0.0; continue; }
                double ky = ky_[j];
                int ny = (j == Ny / 2);
                double complex f0 = G[0][id], f1 = G[1][id], f2 = oddok ? -I * G[2][id] : 0.0, rh = G[3][id];
                double k2 = kx * kx + ky * ky + kz * kz;
                double complex u[3];
                stokes_op(kx, ky, kz, k2, f0, f1, f2, rh, u);
                if (nx || ny || nz) {     // Hermitian part on Nyquist planes, as numpy's real(ifftn(.))
                    double complex v[3];
                    stokes_op(nx ? -kx : kx, ny ? -ky : ky, nz ? -kz : kz, k2, f0, f1, f2, rh, v);
                    for (int c = 0; c < 3; c++) u[c] = 0.5 * (u[c] + v[c]);
                }
                G[0][id] = u[0] * norm; G[1][id] = u[1] * norm;
                G[2][id] = oddok ? I * u[2] * norm : 0.0;
            }
        }
    double t2 = fcm_wtime();
    fftw_execute_r2r(f->pz_even, f->g[0], f->g[0]); fftw_execute_r2r(f->pz_even, f->g[1], f->g[1]);
    fftw_execute_r2r(f->pz_odd, f->g[2] + plane, f->g[2] + plane);
    double t3 = fcm_wtime();
    if (f->noslip) {
        // spectral planes (kx, ky, z) now hold (1/NxNy) x the 2D DFT of u(z); add the wall correction(s) there
        WallSetup W = {Nx, Ny, nzh, f->h, f->Lv[2] / 2, f->noslip_top, f->k0fix, f->kv[0], f->kv[1]};
        wall_correct(&W, G, nk, (size_t)Nyc, 1, Nyc, 0, f->fbar);
    }
    double t4 = fcm_wtime();
    for (int c = 0; c < 3; c++) fftw_execute_dft_c2r(f->p2b, (fftw_complex*)f->g[c], f->g[c]);
    memset(f->g[2], 0, sizeof(double) * plane);                       // u_z = 0 on z = 0 and z = H
    memset(f->g[2] + (size_t)nzh * plane, 0, sizeof(double) * plane);
    double t5 = fcm_wtime();
    f->t_fft = (t1 - t0) + (t3 - t2) + (t5 - t4) + (t2 - t1); f->t_wall = t4 - t3;
    if (getenv("FCM_PROFILE")) fprintf(stderr, "fwd %.3f op %.3f invz %.3f wall %.3f inv2d %.3f\n", t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4);
}

static void slab_interp(FCMSlab* f, int n, const double* Xm, double* U, double* Wo) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], W = 2 * f->P + 1, nzh = f->nzh, Nyp = f->Nyp;
    const double cc = f->h * f->h * f->h / pow(2 * M_PI * f->s * f->s, 1.5);
    // visit the cells in grid order (z plane, x, y) for cache reuse; results go to their own index
    KeyIdx* kp = (KeyIdx*)xmalloc(sizeof(KeyIdx) * (size_t)n);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < n; p++) { kp[p].key = slab_key(f, Xm, p); kp[p].p = p; }
    qsort(kp, (size_t)n, sizeof(KeyIdx), cmp_keyidx);
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < n; m++) {
        const int p = kp[m].p;
        int ix[FCM_MAXW], iy[FCM_MAXW], iz[FCM_MAXW];
        double wx[FCM_MAXW], wy[FCM_MAXW], wz[FCM_MAXW], dx[FCM_MAXW], dy[FCM_MAXW], dz[FCM_MAXW];
        weights(Xm[3 * p], f->h, f->s, f->P, Nx, ix, wx, dx);
        weights(Xm[3 * p + 1], f->h, f->s, f->P, Ny, iy, wy, dy);
        weights(Xm[3 * p + 2], f->h, f->s, f->P, Nz, iz, wz, dz);
        double u[3] = {0, 0, 0}, w[3] = {0, 0, 0};
        for (int k = 0; k < W; k++) {
            int j = iz[k];
            int pl = j <= nzh ? j : Nz - j;
            for (int a = 0; a < W; a++) {
                size_t row = ((size_t)pl * Nx + ix[a]) * Nyp;
                double Su[3], Sy[3];
                for (int c = 0; c < 3; c++) {
                    const double* gp = f->g[c] + row;
                    double su = 0, sy = 0;
                    for (int b = 0; b < W; b++) { double v = gp[iy[b]]; su += v * wy[b]; sy += v * dy[b]; }
                    double sg = j <= nzh ? 1.0 : SIGMA_Z[c];
                    Su[c] = sg * su; Sy[c] = sg * sy;
                }
                double ww = cc * wx[a] * wz[k], dw = cc * dx[a] * wz[k], wd = cc * wx[a] * dz[k];
                for (int c = 0; c < 3; c++) u[c] += ww * Su[c];
                w[0] += wd * Su[1] - ww * Sy[2];
                w[1] += dw * Su[2] - wd * Su[0];
                w[2] += ww * Sy[0] - dw * Su[1];
            }
        }
        for (int c = 0; c < 3; c++) { U[3 * p + c] = u[c]; Wo[3 * p + c] = 0.5 * w[c]; }
    }
    free(kp);
}

void fcm_slab_raw(FCMSlab* f, int n, const double* X, const double* F, const double* T, const double* S,
                  const double* q, double* U, double* W) {
    double* Xm = (double*)xmalloc(sizeof(double) * 3 * (size_t)n);
    for (int p = 0; p < n; p++) for (int d = 0; d < 3; d++) Xm[3 * p + d] = pymod(X[3 * p + d], f->Lv[d]);
    double t0 = fcm_wtime();
    slab_spread(f, n, Xm, F, T, S, q);
    if (f->noslip) {
        const double npl = (double)f->Ns[0] * f->Ns[1];
        const int nzz = f->nzz, Nx = f->Ns[0], Ny = f->Ns[1], Nyp = f->Nyp;
        const size_t plane = f->plane;
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < nzz; m++)
            for (int c = 0; c < 2; c++) {
                double sm = 0;
                for (int i = 0; i < Nx; i++) { const double* r = f->g[c] + (size_t)m * plane + (size_t)i * Nyp; for (int j = 0; j < Ny; j++) sm += r[j]; }
                f->fbar[c * nzz + m] = sm / npl;
            }
    }
    double t1 = fcm_wtime();
    slab_solve(f);
    double t2 = fcm_wtime();
    slab_interp(f, n, Xm, U, W);
    double t3 = fcm_wtime();
    f->t_spread = t1 - t0; f->t_interp = t3 - t2;
    free(Xm);
}

double* fcm_slab_grid_copy(const FCMSlab* f) {
    double* out = (double*)xmalloc(sizeof(double) * 3 * (size_t)f->Ns[0] * f->Ns[1] * f->nzz);
    size_t m = 0;
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < f->Ns[0]; i++)
            for (int j = 0; j < f->Ns[1]; j++)
                for (int k = 0; k < f->nzz; k++) out[m++] = f->g[c][((size_t)k * f->Ns[0] + i) * f->Nyp + j];
    return out;
}

#include "fcm_mpi.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fcm_kernels.h"
#include "util.h"
#include "wall.h"

static double now(void) { return MPI_Wtime(); }

static double* alloc_real(size_t n) {
    double* p = fftw_alloc_real(n ? n : 1);
    if (!p) fcm_error("out of memory (FFTW array of %zu doubles)", n);
    return p;
}

static double ext(double a1, double a2, double p, const double L[2]) {
    return (a2 * pow(L[1], p) - a1 * pow(L[0], p)) / (pow(L[1], p) - pow(L[0], p));
}

// Layouts. Real (spreading, velocity): [x local][y padded to Nyp][z plane 0..nzh], z fastest.
// Spectral (after the 2D r2c, transposed by FFTW-MPI): [ky local][kx][z], complex.
void fcm_slab_mpi_init(FCMSlabMPI* f, const double L[3], double sigma, double h_in, int P_in, int noslip, int planMeasure,
                       int fftgood, MPI_Comm comm) {
    static const FCMSlabMPI zero;
    *f = zero;
    for (int d = 0; d < 3; d++) f->Lv[d] = L[d];
    f->s = sigma;
    f->noslip = noslip;
    f->comm = comm;
    MPI_Comm_rank(comm, &f->rank); MPI_Comm_size(comm, &f->nranks);
    fcm_grid(f->Lv, h_in > 0 ? h_in : sigma, fftgood, f->Ns, &f->h);
    f->P = P_in < 0 ? (int)ceil(3.5 * sigma / f->h) : P_in;
    if (2 * f->P + 1 > FCM_MAXW) fcm_error("stencil P = %d is too wide (at most %d)", f->P, (FCM_MAXW - 1) / 2);
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], rank = f->rank, nranks = f->nranks;
    f->nzh = Nz / 2; f->nzz = f->nzh + 1; f->Nyc = Ny / 2 + 1; f->Nyp = 2 * f->Nyc;
    const int nzh = f->nzh, nzz = f->nzz, Nyc = f->Nyc, Nyp = f->Nyp;
    if (nzh < 3) fcm_error("FCMSlabMPI: grid too small in z");
    ptrdiff_t nc[2] = {Nx, Nyc};
    ptrdiff_t alloc = fftw_mpi_local_size_many_transposed(2, nc, nzz, FFTW_MPI_DEFAULT_BLOCK, FFTW_MPI_DEFAULT_BLOCK,
                                                          comm, &f->nxl, &f->x0, &f->nyl, &f->y0);
    const ptrdiff_t nxl = f->nxl, nyl = f->nyl;
    // FFTW-MPI gives each rank ceil(Nx/ranks) x planes (and ceil(Nyc/ranks) ky columns after the transpose), so
    // with many ranks the last ones may get none: they are allowed and only take part in the transposes
    if (nranks > Nx) {
        int best = 1;
        for (int np = 1; np <= Nx; np++) { int b = (Nx + np - 1) / np; if ((long)(np - 1) * b < Nx) best = np; }
        fcm_error("FCMSlabMPI: %d MPI ranks for %d x planes; use at most %d ranks for this grid", nranks, Nx, best);
    }
    if (rank == 0 && (nxl * nranks > Nx || nyl * nranks > Nyc) && ((nranks - 1) * nxl >= Nx || (nranks - 1) * ((Nyc + nranks - 1) / nranks) >= Nyc))
        fprintf(stderr, "note: with %d ranks some ranks hold no x planes or ky columns (grid %d x %d); they idle in part of each step\n", nranks, Nx, Ny);
    f->nreal = 2 * (size_t)alloc;
    if (f->nreal < 2) f->nreal = 2;
    for (int c = 0; c < 4; c++) f->g[c] = alloc_real(f->nreal);
    for (int d = 0; d < 3; d++) {
        int n = f->Ns[d];
        double val = 1.0 / (n * f->h);
        f->kv[d] = (double*)xmalloc(sizeof(double) * (size_t)n);
        for (int m = 0; m < n; m++) { int fr = m < n / 2 ? m : m - n; f->kv[d][m] = (2 * M_PI) * (fr * val); }
    }
    unsigned flag = planMeasure ? FFTW_MEASURE : FFTW_ESTIMATE;
    fftw_r2r_kind ke = FFTW_REDFT00, ko = FFTW_RODFT00;
    int nze = nzz, nzo = nzh - 1;
    double** g = f->g;
    if (nxl > 0) {
        f->pz_even = fftw_plan_many_r2r(1, &nze, (int)(nxl * Nyp), g[0], NULL, 1, nzz, g[0], NULL, 1, nzz, &ke, flag);
        f->pz_odd = fftw_plan_many_r2r(1, &nzo, (int)(nxl * Nyp), g[2] + 1, NULL, 1, nzz, g[2] + 1, NULL, 1, nzz, &ko, flag);
    }
    if (nyl > 0) {   // z transforms on the complex spectral planes: real and imaginary parts, stride 2
        fftw_iodim d1 = {nzz, 2, 2}, d1o = {nzh - 1, 2, 2};
        fftw_iodim hm[2] = {{(int)(nyl * Nx), 2 * nzz, 2 * nzz}, {2, 1, 1}};
        f->pzc_even = fftw_plan_guru_r2r(1, &d1, 2, hm, g[0], g[0], &ke, flag);
        f->pzc_odd = fftw_plan_guru_r2r(1, &d1o, 2, hm, g[2] + 2, g[2] + 2, &ko, flag);
    }
    ptrdiff_t n2[2] = {Nx, Ny};
    f->p2f = fftw_mpi_plan_many_dft_r2c(2, n2, nzz, FFTW_MPI_DEFAULT_BLOCK, FFTW_MPI_DEFAULT_BLOCK, g[0], (fftw_complex*)g[0],
                                        comm, flag | FFTW_MPI_TRANSPOSED_OUT);
    f->p2b = fftw_mpi_plan_many_dft_c2r(2, n2, nzz, FFTW_MPI_DEFAULT_BLOCK, FFTW_MPI_DEFAULT_BLOCK, (fftw_complex*)g[0], g[0],
                                        comm, flag | FFTW_MPI_TRANSPOSED_IN);
    if ((nxl > 0 && (!f->pz_even || !f->pz_odd)) || !f->p2f || !f->p2b || (nyl > 0 && (!f->pzc_even || !f->pzc_odd)))
        fcm_error("FCMSlabMPI: FFTW planning failed");
    for (int c = 0; c < 4; c++) memset(g[c], 0, sizeof(double) * f->nreal);
    if (noslip) f->fbar = (double*)xcalloc(2 * (size_t)nzz, sizeof(double));
    // self-terms on rank 0 with the serial periodic solver, then broadcast
    double st[3] = {0, 0, 0};
    if (rank == 0) {
        if (noslip) {      // NoSlipSlab._calibrate: 40- and 80-cell cubes at this h, extrapolated
            double Lc[2], t[2], r[2], d[2];
            const int ns[2] = {40, 80};
            for (int m = 0; m < 2; m++) {
                double Lm = ns[m] * f->h;
                double Lv[3] = {Lm, Lm, Lm};
                FCM c;
                fcm_init(&c, Lv, f->s, f->h, -1, 0, 0, 0);
                Lc[m] = Lm; t[m] = c.self_t; r[m] = c.self_r; d[m] = c.self_d;
                fcm_free(&c);
            }
            st[0] = ext(t[0], t[1], 1, Lc); st[1] = ext(r[0], r[1], 3, Lc); st[2] = ext(d[0], d[1], 3, Lc);
        } else {           // PointSquirmers._calibrate in the doubled periodic box (one cell, no image)
            FCM c;
            fcm_init(&c, L, sigma, h_in, P_in, 0, 0, fftgood);
            st[0] = c.self_t; st[1] = c.self_r; st[2] = c.self_d;
            fcm_free(&c);
        }
    }
    MPI_Bcast(st, 3, MPI_DOUBLE, 0, comm);
    f->self_t = st[0]; f->self_r = st[1]; f->self_d = st[2];
}

void fcm_slab_mpi_free(FCMSlabMPI* f) {
    fftw_plan plans[6] = {f->pz_even, f->pz_odd, f->pzc_even, f->pzc_odd, f->p2f, f->p2b};
    for (int c = 0; c < 4; c++) fftw_free(f->g[c]);
    for (int k = 0; k < 6; k++) if (plans[k]) fftw_destroy_plan(plans[k]);
    for (int d = 0; d < 3; d++) free(f->kv[d]);
    free(f->fbar);
}

// within a block, visit the cells in grid order (x, y, z plane) so their stencils share cache lines
static long mpi_key(const FCMSlabMPI* f, const double* Xm, int p) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2];
    long iz0 = pymodi((long)floor(Xm[3 * p + 2] / f->h), Nz); if (iz0 > f->nzh) iz0 = Nz - iz0;
    return (pymodi((long)floor(Xm[3 * p] / f->h), Nx) * Ny + pymodi((long)floor(Xm[3 * p + 1] / f->h), Ny)) * (long)f->nzz + iz0;
}

static void mpi_deposit(FCMSlabMPI* f, int p, const double* Xm, const double* F, const double* T, const double* S,
                        const double* q, double cc) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], W = 2 * f->P + 1, nzh = f->nzh, nzz = f->nzz, Nyp = f->Nyp;
    const ptrdiff_t x0 = f->x0, nxl = f->nxl;
    int ix[FCM_MAXW], iy[FCM_MAXW], iz[FCM_MAXW];
    double wx[FCM_MAXW], wy[FCM_MAXW], wz[FCM_MAXW], dx[FCM_MAXW], dy[FCM_MAXW], dz[FCM_MAXW];
    weights(Xm[3 * p], f->h, f->s, f->P, Nx, ix, wx, dx);
    weights(Xm[3 * p + 1], f->h, f->s, f->P, Ny, iy, wy, dy);
    weights(Xm[3 * p + 2], f->h, f->s, f->P, Nz, iz, wz, dz);
    int pl[FCM_MAXW]; double mult[4][FCM_MAXW];
    for (int k = 0; k < W; k++) {
        int j = iz[k];
        pl[k] = j <= nzh ? j : Nz - j;
        for (int c = 0; c < 4; c++) mult[c][k] = (j <= nzh ? 1.0 : 0.0) + (((Nz - j) % Nz) <= nzh ? SIGMA_Z[c] : 0.0);
    }
    const double* fp = F + 3 * p; const double* t = T + 3 * p; const double* Sp = S + 9 * p; const double* qq = q + 3 * p;
    const double A[4][4] = {
        {fp[0], Sp[0], Sp[1] + 0.5 * t[2], Sp[2] - 0.5 * t[1]},
        {fp[1], Sp[3] - 0.5 * t[2], Sp[4], Sp[5] + 0.5 * t[0]},
        {fp[2], Sp[6] + 0.5 * t[1], Sp[7] - 0.5 * t[0], Sp[8]},
        {0.0, qq[0], qq[1], qq[2]}};
    for (int a = 0; a < W; a++) {
        ptrdiff_t il = ix[a] - x0;
        if (il < 0 || il >= nxl) continue;
        for (int b = 0; b < W; b++) {
            double wxy = cc * wx[a] * wy[b], dxy = cc * dx[a] * wy[b], wdy = cc * wx[a] * dy[b];
            size_t base = ((size_t)il * Nyp + iy[b]) * nzz;
            for (int c = 0; c < 4; c++) {
                double al = A[c][0] * wxy + A[c][1] * dxy + A[c][2] * wdy, be = A[c][3] * wxy;
                double* gp = f->g[c] + base;
                for (int k = 0; k < W; k++) gp[pl[k]] += mult[c][k] * (al * wz[k] + be * dz[k]);
            }
        }
    }
}

static void mpi_spread(FCMSlabMPI* f, int n, const double* Xm, const double* F, const double* T, const double* S,
                       const double* q) {
    const int Nx = f->Ns[0], W = 2 * f->P + 1, P = f->P;
    const ptrdiff_t x0 = f->x0, nxl = f->nxl;
    for (int c = 0; c < 4; c++) memset(f->g[c], 0, sizeof(double) * (size_t)nxl * f->Nyp * f->nzz);
    const double cc = 1.0 / pow(2 * M_PI * f->s * f->s, 1.5);
    // cells whose x stencil reaches this rank's planes, coloured by global x-block of width 2P+1
    int nb = imax(1, Nx / W);
    int* bof = (int*)xmalloc(sizeof(int) * (size_t)n);
    int* start = (int*)xmalloc(sizeof(int) * ((size_t)nb + 1));
    int* blk = (int*)xmalloc(sizeof(int) * (size_t)n);
    for (int p = 0; p < n; p++) {
        long i0 = (long)floor(Xm[3 * p] / f->h);
        int mine = 0;
        for (int a = 0; a < W && !mine; a++) { long ii = pymodi(i0 + a - P, Nx); mine = (ii >= x0 && ii < x0 + nxl); }
        bof[p] = mine ? imin(nb - 1, (int)(pymodi(i0, Nx) / W)) : -1;
    }
    group_by_block(n, bof, nb, start, blk);
    KeyIdx* kp = (KeyIdx*)xmalloc(sizeof(KeyIdx) * (size_t)start[nb]);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < nb; b++) {
        for (int m = start[b]; m < start[b + 1]; m++) { kp[m].key = mpi_key(f, Xm, blk[m]); kp[m].p = blk[m]; }
        qsort(kp + start[b], (size_t)(start[b + 1] - start[b]), sizeof(KeyIdx), cmp_keyidx);
        for (int m = start[b]; m < start[b + 1]; m++) blk[m] = kp[m].p;
    }
    free(kp);
    if (nb < 3) {
        for (int b = 0; b < nb; b++)
            for (int m = start[b]; m < start[b + 1]; m++) mpi_deposit(f, blk[m], Xm, F, T, S, q, cc);
    } else {
        int last = (nb % 2) ? nb - 1 : -1;
        int* list = (int*)xmalloc(sizeof(int) * (size_t)nb);
        for (int ph = 0; ph < 3; ph++) {
            int nl = 0;
            if (ph < 2) { for (int b = ph; b < nb; b += 2) if (b != last && start[b + 1] > start[b]) list[nl++] = b; }
            else if (last >= 0) list[nl++] = last;
            #pragma omp parallel for schedule(dynamic, 1)
            for (int m = 0; m < nl; m++)
                for (int k = start[list[m]]; k < start[list[m] + 1]; k++) mpi_deposit(f, blk[k], Xm, F, T, S, q, cc);
        }
        free(list);
    }
    free(bof); free(start); free(blk);
}

static void mpi_solve(FCMSlabMPI* f) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], nzh = f->nzh, nzz = f->nzz;
    const ptrdiff_t nxl = f->nxl, nyl = f->nyl, y0 = f->y0;
    static const int even[3] = {0, 1, 3};
    double** g = f->g;
    double t0 = now();
    if (nxl > 0) {
        for (int c = 0; c < 3; c++) fftw_execute_r2r(f->pz_even, g[even[c]], g[even[c]]);
        fftw_execute_r2r(f->pz_odd, g[2] + 1, g[2] + 1);
    }
    for (int c = 0; c < 4; c++) fftw_mpi_execute_dft_r2c(f->p2f, g[c], (fftw_complex*)g[c]);
    double t1 = now();
    double complex* G[4];
    for (int c = 0; c < 4; c++) G[c] = (double complex*)g[c];
    const double norm = 1.0 / ((double)Nx * Ny * Nz);
    const double *kx_ = f->kv[0], *ky_ = f->kv[1], *kz_ = f->kv[2];
    #pragma omp parallel for collapse(2) schedule(static)
    for (ptrdiff_t jl = 0; jl < nyl; jl++)
        for (int i = 0; i < Nx; i++) {
            int jc = (int)(y0 + jl);
            double kx = kx_[i], ky = ky_[jc];
            int nx = (i == Nx / 2), ny = (jc == Ny / 2);
            size_t base = ((size_t)jl * Nx + i) * nzz;
            for (int l = 0; l <= nzh; l++) {
                size_t id = base + l;
                if (l == 0 && i == 0 && jc == 0) { G[0][id] = G[1][id] = G[2][id] = 0.0; continue; }
                double kz = kz_[l];
                int oddok = (l >= 1 && l <= nzh - 1), nz = (l == nzh);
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
    double t2 = now();
    if (nyl > 0) {
        fftw_execute_r2r(f->pzc_even, g[0], g[0]); fftw_execute_r2r(f->pzc_even, g[1], g[1]);
        fftw_execute_r2r(f->pzc_odd, g[2] + 2, g[2] + 2);
    }
    double t3 = now();
    if (nyl > 0) {          // u_z = 0 on z = 0 and z = H (stale values from the forward transform)
        #pragma omp parallel for schedule(static)
        for (ptrdiff_t r = 0; r < nyl * Nx; r++) { G[2][r * nzz] = 0.0; G[2][r * nzz + nzh] = 0.0; }
    }
    if (f->noslip && nyl > 0) {
        // spectral planes (kx, ky, z) hold (1/NxNy) x the 2D DFT of the free-slip u(z); add the wall correction(s)
        WallSetup W = {Nx, Ny, nzh, f->h, f->Lv[2] / 2, f->noslip_top, f->k0fix, f->kv[0], f->kv[1]};
        wall_correct(&W, G, 1, (size_t)nzz, (size_t)Nx * nzz, (int)nyl, (int)y0, f->fbar);
    }
    double t4 = now();
    for (int c = 0; c < 3; c++) fftw_mpi_execute_dft_c2r(f->p2b, (fftw_complex*)g[c], g[c]);
    double t5 = now();
    f->t_fft = (t1 - t0) + (t2 - t1) + (t3 - t2) + (t5 - t4); f->t_wall = t4 - t3;
    if (getenv("FCM_PROFILE") && f->rank == 0)
        fprintf(stderr, "fwd %.3f op %.3f invz %.3f wall %.3f inv2d %.3f\n", t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4);
}

static void mpi_interp(FCMSlabMPI* f, int n, const double* Xm, double* U, double* Wo) {
    const int Nx = f->Ns[0], Ny = f->Ns[1], Nz = f->Ns[2], W = 2 * f->P + 1, nzh = f->nzh, nzz = f->nzz, Nyp = f->Nyp;
    const ptrdiff_t x0 = f->x0, nxl = f->nxl;
    const double cc = f->h * f->h * f->h / pow(2 * M_PI * f->s * f->s, 1.5);
    double* buf = (double*)xcalloc(6 * (size_t)n, sizeof(double));
    KeyIdx* kp = (KeyIdx*)xmalloc(sizeof(KeyIdx) * (size_t)n);      // grid order (x, y, z plane) for cache reuse
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < n; p++) { kp[p].key = mpi_key(f, Xm, p); kp[p].p = p; }
    qsort(kp, (size_t)n, sizeof(KeyIdx), cmp_keyidx);
    #pragma omp parallel for schedule(dynamic, 64)
    for (int m = 0; m < n; m++) {
        const int p = kp[m].p;
        int ix[FCM_MAXW], iy[FCM_MAXW], iz[FCM_MAXW];
        double wx[FCM_MAXW], wy[FCM_MAXW], wz[FCM_MAXW], dx[FCM_MAXW], dy[FCM_MAXW], dz[FCM_MAXW];
        weights(Xm[3 * p], f->h, f->s, f->P, Nx, ix, wx, dx);
        int mine = 0;
        for (int a = 0; a < W; a++) if (ix[a] >= x0 && ix[a] < x0 + nxl) { mine = 1; break; }
        if (!mine) continue;
        weights(Xm[3 * p + 1], f->h, f->s, f->P, Ny, iy, wy, dy);
        weights(Xm[3 * p + 2], f->h, f->s, f->P, Nz, iz, wz, dz);
        int pl[FCM_MAXW]; double sg[3][FCM_MAXW];
        for (int k = 0; k < W; k++) {
            int j = iz[k];
            pl[k] = j <= nzh ? j : Nz - j;
            for (int c = 0; c < 3; c++) sg[c][k] = j <= nzh ? 1.0 : SIGMA_Z[c];
        }
        double u[3] = {0, 0, 0}, w[3] = {0, 0, 0};
        for (int a = 0; a < W; a++) {
            ptrdiff_t il = ix[a] - x0;
            if (il < 0 || il >= nxl) continue;
            for (int b = 0; b < W; b++) {
                size_t base = ((size_t)il * Nyp + iy[b]) * nzz;
                double Su[3], Sd[3];
                for (int c = 0; c < 3; c++) {
                    const double* gp = f->g[c] + base;
                    double su = 0, sd = 0;
                    for (int k = 0; k < W; k++) { double v = sg[c][k] * gp[pl[k]]; su += v * wz[k]; sd += v * dz[k]; }
                    Su[c] = su; Sd[c] = sd;
                }
                double wxy = cc * wx[a] * wy[b], dxy = cc * dx[a] * wy[b], wdy = cc * wx[a] * dy[b];
                for (int c = 0; c < 3; c++) u[c] += wxy * Su[c];
                w[0] += wxy * Sd[1] - wdy * Su[2];
                w[1] += dxy * Su[2] - wxy * Sd[0];
                w[2] += wdy * Su[0] - dxy * Su[1];
            }
        }
        for (int c = 0; c < 3; c++) { buf[6 * (size_t)p + c] = u[c]; buf[6 * (size_t)p + 3 + c] = 0.5 * w[c]; }
    }
    free(kp);
    if (f->nranks > 1) MPI_Allreduce(MPI_IN_PLACE, buf, 6 * n, MPI_DOUBLE, MPI_SUM, f->comm);
    for (int p = 0; p < n; p++)
        for (int c = 0; c < 3; c++) { U[3 * p + c] = buf[6 * (size_t)p + c]; Wo[3 * p + c] = buf[6 * (size_t)p + 3 + c]; }
    free(buf);
}

void fcm_slab_mpi_raw(FCMSlabMPI* f, int n, const double* X, const double* F, const double* T, const double* S,
                      const double* q, double* U, double* W) {
    double* Xm = (double*)xmalloc(sizeof(double) * 3 * (size_t)n);
    for (int p = 0; p < n; p++) for (int d = 0; d < 3; d++) Xm[3 * p + d] = pymod(X[3 * p + d], f->Lv[d]);
    double t0 = now();
    mpi_spread(f, n, Xm, F, T, S, q);
    if (f->noslip) {
        const double npl = (double)f->Ns[0] * f->Ns[1];
        const int nzz = f->nzz, Nyp = f->Nyp;
        double* loc = (double*)xcalloc(2 * (size_t)nzz, sizeof(double));
        for (int c = 0; c < 2; c++)
            for (ptrdiff_t il = 0; il < f->nxl; il++)
                for (int j = 0; j < f->Ns[1]; j++) {
                    const double* r = f->g[c] + ((size_t)il * Nyp + j) * nzz;
                    for (int m = 0; m < nzz; m++) loc[c * nzz + m] += r[m];
                }
        MPI_Allreduce(loc, f->fbar, 2 * nzz, MPI_DOUBLE, MPI_SUM, f->comm);
        for (int m = 0; m < 2 * nzz; m++) f->fbar[m] /= npl;
        free(loc);
    }
    double t1 = now();
    mpi_solve(f);
    double t2 = now();
    mpi_interp(f, n, Xm, U, W);
    double t3 = now();
    f->t_spread = t1 - t0; f->t_interp = t3 - t2;
    free(Xm);
}

#include "wall.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "util.h"

void wall_solve4(double M[4][4], double r[4]) {
    for (int c = 0; c < 4; c++) {
        int p = c;
        for (int i = c + 1; i < 4; i++) if (fabs(M[i][c]) > fabs(M[p][c])) p = i;
        if (p != c) {
            for (int j = 0; j < 4; j++) { double t = M[c][j]; M[c][j] = M[p][j]; M[p][j] = t; }
            double t = r[c]; r[c] = r[p]; r[p] = t;
        }
        for (int i = c + 1; i < 4; i++) {
            double f = M[i][c] / M[c][c];
            for (int j = c; j < 4; j++) M[i][j] -= f * M[c][j];
            r[i] -= f * r[c];
        }
    }
    for (int c = 3; c >= 0; c--) {
        double v = r[c];
        for (int j = c + 1; j < 4; j++) v -= M[c][j] * r[j];
        r[c] = v / M[c][c];
    }
}

void wall_correct(const WallSetup* S, double complex* const* G, size_t sm, size_t si, size_t sj, int nj, int j0,
                  const double* fbar) {
    const int nzh = S->nzh, nzz = nzh + 1, Nx = S->Nx, Ny = S->Ny, top = S->top;
    const double h = S->h, H = S->H;
    // k = 0 (only on the rank that holds ky index 0)
    if (j0 == 0 && nj > 0) {
        double* F = (double*)xcalloc((size_t)nzz, sizeof(double));
        double* u = (double*)xcalloc((size_t)nzz, sizeof(double));
        double* w = (double*)xcalloc((size_t)nzz, sizeof(double));     // du (one wall) or int_0^z F (two walls)
        for (int c = 0; c < 2; c++) {
            const double* fb = fbar + c * nzz;
            F[0] = 0.0; u[0] = 0.0; w[0] = 0.0;
            for (int m = 1; m < nzz; m++) F[m] = F[m - 1] + 0.5 * (fb[m] + fb[m - 1]) * h;   // int_0^z fbar
            if (!top) {        // u' = F(H) - F(z), u(0) = 0  (as noslip.py)
                for (int m = 0; m < nzz; m++) w[m] = F[nzz - 1] - F[m];
                for (int m = 1; m < nzz; m++) u[m] = u[m - 1] + 0.5 * (w[m] + w[m - 1]) * h;
            } else {           // u' = C - F(z), u(0) = u(H) = 0
                for (int m = 1; m < nzz; m++) w[m] = w[m - 1] + 0.5 * (F[m] + F[m - 1]) * h;
                double C = w[nzz - 1] / (nzh * h);
                for (int m = 1; m < nzz; m++) u[m] = C * (m * h) - w[m];
            }
            int replace = top || S->k0fix;
            for (int m = 0; m < nzz; m++) {
                double complex* g = &G[c][m * sm];
                *g += u[m] - (replace ? creal(*g) : 0.0);
            }
        }
        free(F); free(u); free(w);
    }
    #pragma omp parallel
    {
        double* buf = (double*)xmalloc(sizeof(double) * 7 * (size_t)nzz);
        double *p = buf, *tt0 = buf + nzz, *ph0 = buf + 2 * nzz, *pw0 = buf + 3 * nzz;
        double *tt1 = buf + 4 * nzz, *ph1 = buf + 5 * nzz, *pw1 = buf + 6 * nzz;
        #pragma omp for collapse(2) schedule(static)
        for (int i = 0; i < Nx; i++)
            for (int jl = 0; jl < nj; jl++) {
                int j = j0 + jl;
                if (i == 0 && j == 0) continue;
                double KX = S->kx[i], KY = S->ky[j];
                double k = sqrt(KX * KX + KY * KY);
                double ax = KX / k, ay = KY / k;
                double r = exp(-k * h);
                p[0] = 1.0;
                for (int m = 1; m < nzz; m++) p[m] = p[m - 1] * r;
                double eH = exp(-k * H);
                if (!top) {
                    double M[4][4] = {
                        {1, 0, eH, H * eH},
                        {-k, 1, k * eH, -(1 - k * H) * eH},
                        {eH, H * eH, 1, 0},
                        {k * k * eH, (-2 * k + k * k * H) * eH, k * k, -2 * k}};
                    double c[4] = {0, 1, 0, 0};
                    wall_solve4(M, c);
                    for (int m = 0; m < nzz; m++) {
                        double z = m * h, s = H - z, e1 = p[m], e3 = p[nzh - m];
                        tt0[m] = (e1 + eH * e3) / (1 + eH * eH);
                        ph0[m] = c[0] * (-k * e1) + c[1] * ((1 - k * z) * e1) + c[2] * (k * e3) + c[3] * (-(1 - k * s) * e3);
                        pw0[m] = k * (c[0] * e1 + c[1] * z * e1 + c[2] * e3 + c[3] * s * e3);
                    }
                } else {
                    double M0[4][4] = {
                        {1, 0, eH, H * eH},
                        {-k, 1, k * eH, -(1 - k * H) * eH},
                        {eH, H * eH, 1, 0},
                        {-k * eH, (1 - k * H) * eH, k, -1}};
                    double M1[4][4];
                    memcpy(M1, M0, sizeof M1);
                    double a[4] = {0, 1, 0, 0}, b[4] = {0, 0, 0, 1};   // w'(0) = 1, or w'(H) = 1
                    wall_solve4(M0, a); wall_solve4(M1, b);
                    double den = 1 - eH * eH;
                    for (int m = 0; m < nzz; m++) {
                        double z = m * h, s = H - z, e1 = p[m], e3 = p[nzh - m];
                        tt0[m] = (e1 - eH * e3) / den;            // sinh k(H - z) / sinh kH
                        tt1[m] = (e3 - eH * e1) / den;            // sinh kz / sinh kH
                        double d1 = -k * e1, d2 = (1 - k * z) * e1, d3 = k * e3, d4 = -(1 - k * s) * e3;
                        ph0[m] = a[0] * d1 + a[1] * d2 + a[2] * d3 + a[3] * d4;
                        ph1[m] = b[0] * d1 + b[1] * d2 + b[2] * d3 + b[3] * d4;
                        pw0[m] = k * (a[0] * e1 + a[1] * z * e1 + a[2] * e3 + a[3] * s * e3);
                        pw1[m] = k * (b[0] * e1 + b[1] * z * e1 + b[2] * e3 + b[3] * s * e3);
                    }
                }
                int nx = (i == Nx / 2), ny = (j == Ny / 2);
                double cxy = (nx == ny) ? 1.0 : 0.0;        // Hermitian part on the Nyquist lines
                double bx = nx ? 0.0 : ax, by = ny ? 0.0 : ay;
                size_t base = (size_t)i * si + (size_t)jl * sj;
                // required tangential corrections on the wall(s)
                double complex b00 = -G[0][base], b01 = -G[1][base], b10 = 0.0, b11 = 0.0;
                if (top) { b10 = -G[0][base + (size_t)nzh * sm]; b11 = -G[1][base + (size_t)nzh * sm]; }
                for (int m = 0; m < nzz; m++) {
                    size_t q = base + (size_t)m * sm;
                    double ph = ph0[m], tt = tt0[m];
                    double complex ux = b00 * (ax * ax * ph + ay * ay * tt) + cxy * b01 * (ax * ay * (ph - tt));
                    double complex uy = cxy * b00 * (ax * ay * (ph - tt)) + b01 * (ay * ay * ph + ax * ax * tt);
                    double complex uz = -I * pw0[m] * (bx * b00 + by * b01);
                    if (top) {
                        double ph_ = ph1[m], tt_ = tt1[m];
                        ux += b10 * (ax * ax * ph_ + ay * ay * tt_) + cxy * b11 * (ax * ay * (ph_ - tt_));
                        uy += cxy * b10 * (ax * ay * (ph_ - tt_)) + b11 * (ay * ay * ph_ + ax * ax * tt_);
                        uz += -I * pw1[m] * (bx * b10 + by * b11);
                    }
                    G[0][q] += ux; G[1][q] += uy;
                    if (m >= 1 && m <= nzh - 1) G[2][q] += uz;
                }
            }
        free(buf);
    }
}

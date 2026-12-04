/* No-slip wall correction(s) for the half-domain slab solvers (noslip.py, extended to a no-slip lid).
   The free-slip (mirror) solution already has w = 0 and du/dz = dv/dz = 0 on z = 0 and z = H. For every horizontal
   wavevector k a homogeneous Stokes flow is added in 0 < z < H that cancels the tangential velocity on the bottom
   (top = 0: the lid stays stress-free, w(H) = w''(H) = 0) or on both walls (top = 1: no-slip lid):
     toroidal (vertical vorticity) part: T'' = k^2 T with the prescribed T on the wall(s);
     poloidal part: w = (A + B z) e^{-kz} + (C + D s) e^{-ks}, s = H - z, horizontal part along k_hat = (i/k) w'.
     k = 0: the horizontal-mean flow solves mu u'' = -fbar with u(0) = 0 and u'(H) = 0 (one wall) or u(H) = 0 (two).
   Profiles are evaluated on the fly from powers of e^{-k h} (no stored 3D tables). */
#ifndef FCM_WALL_H
#define FCM_WALL_H
#include <complex.h>
#include <stddef.h>

typedef struct {
    int Nx, Ny, nzh;
    double h, H;
    int top;                         /* no-slip lid at z = H */
    int k0fix;                       /* one wall: replace (not add to) the free-slip horizontal-mean flow */
    const double* kx;                /* kx[i], i < Nx */
    const double* ky;                /* ky[j], global j < Ny/2 + 1 */
} WallSetup;

/* 4 x 4 linear system M x = r by Gaussian elimination with partial pivoting; r is overwritten by x */
void wall_solve4(double M[4][4], double r[4]);

/* G[c] (c = 0, 1, 2): spectral planes after the inverse z transform, (1/NxNy) x the 2D DFT of the free-slip u(z);
   element (plane m, kx index i, local ky index jl) at offset m*sm + i*si + jl*sj, global ky index j0 + jl.
   fbar: horizontal-mean force density (2 x (nzh+1)). Adds the correction in place. */
void wall_correct(const WallSetup* S, double complex* const* G, size_t sm, size_t si, size_t sj, int nj, int j0,
                  const double* fbar);

#endif

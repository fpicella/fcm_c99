"""Continuum description of the vertical motion of gyrotactic squirmers (orientation in a vertical plane,
planar = xz), used by tests/validate_accumulation.py.

The orientation angle phi from the vertical obeys d phi = -sin(phi)/(2B) dt + sqrt(2 Dr) dW, with the stationary
distribution p ~ exp(kappa cos phi), kappa = 1/(2 B Dr). A cell moves vertically at U0 cos(phi) - Vs.
  mean_and_diffusivity(B, Dr): <cos phi> and the vertical diffusivity D = U0^2 int_0^inf C(t) dt
      (generalised Taylor dispersion), so that the drift-diffusion model of Pedley & Kessler, used by Ghorai &
      Hill (1999), has W_c = U0 <cos phi> - Vs and D; its equilibrium decay length is D / W_c (their eq. 21).
  decay_length_exact(B, Dr, Vs): far-field decay length of the stationary density for the particle model itself,
      P(z, phi) = exp(z / l) f(phi), from the Fokker-Planck equation (generalised eigenvalue problem); it tends
      to D / W_c when the persistence length U0 tau is small compared with D / W_c.
  effective_Dr(Dr, dt): fcm_slab adds sqrt(2 Dr dt) xi x e to e and renormalises, i.e. it rotates e by
      atan(sqrt(2 Dr dt) xi) per step; the rotational diffusivity of the scheme is E[atan^2] / (2 dt),
      approximately Dr (1 - 4 Dr dt). Use it in the formulas above when Dr dt is not small.
  profile_GH(z, z0, z1, l): exponential profile of Ghorai & Hill (1999, eq. 21) on z0 < z < z1, mean 1.
  drift_diffusion(z, z0, z1, D, Wc, times): solution of the same continuum model in time, dn/dt + Wc dn/dz = D d2n/dz2
      with no flux at z0 and z1 and n = 1 at t = 0; it tends to profile_GH(z, z0, z1, D / Wc).
"""
import numpy as np


def _ops(n):
    phi = np.arange(n) * 2 * np.pi / n; dp = phi[1]; I = np.eye(n)
    D1 = (np.roll(I, 1, 1) - np.roll(I, -1, 1)) / (2 * dp)
    D2 = (np.roll(I, -1, 1) - 2 * I + np.roll(I, 1, 1)) / dp ** 2
    return phi, dp, D1, D2


def mean_and_diffusivity(B, Dr, U0=1.0, n=512):
    phi, dp, D1, D2 = _ops(n)
    p = np.exp(np.cos(phi) / (2 * B * Dr)); p /= p.sum() * dp
    m = (p * np.cos(phi)).sum() * dp
    L = Dr * D2 - np.diag(np.sin(phi) / (2 * B)) @ D1          # generator of the orientation process
    A = np.vstack([L, p * dp]); b = np.concatenate([-(np.cos(phi) - m), [0.0]])
    g = np.linalg.lstsq(A, b, rcond=None)[0]
    D = U0 ** 2 * (p * g * (np.cos(phi) - m)).sum() * dp
    var = (p * (np.cos(phi) - m) ** 2).sum() * dp
    return m, D, D / (U0 ** 2 * var)                            # <cos phi>, D, correlation time


def decay_length_exact(B, Dr, Vs, U0=1.0, n=256):
    import scipy.linalg as sl
    phi, dp, D1, D2 = _ops(n)
    Ld = Dr * D2 + D1 @ np.diag(np.sin(phi) / (2 * B))           # Fokker-Planck operator in phi
    w, v = sl.eig(Ld, np.diag(U0 * np.cos(phi) - Vs))
    s = [w[k].real for k in range(n) if np.isfinite(w[k]) and abs(w[k].imag) < 1e-8 and w[k].real > 1e-9
         and (np.all(v[:, k].real > 0) or np.all(v[:, k].real < 0))]
    return 1 / min(s)


def profile_GH(z, z0, z1, l):
    lam = z1 - z0
    return lam / l * np.exp((z - z0) / l) / (np.exp(lam / l) - 1)


def effective_Dr(Dr, dt, n=200):
    x, w = np.polynomial.hermite_e.hermegauss(n)                # probabilists' Gauss-Hermite rule
    s = np.sqrt(2 * Dr * dt)
    return float((w * np.arctan(s * x) ** 2).sum() / w.sum() / (2 * dt))


def drift_diffusion(z, z0, z1, D, Wc, times, n=400):
    """n(z, t) / n_mean for each t in times (array len(times) x len(z)), finite volumes with Scharfetter-Gummel fluxes
    (exact for the steady exponential profile), exact in time (matrix exponential)."""
    import scipy.linalg as sl
    dz = (z1 - z0) / n; zc = z0 + dz * (np.arange(n) + 0.5); P = Wc * dz / D
    bern = lambda x: x / np.expm1(x) if x != 0 else 1.0
    a, b = D / dz ** 2 * bern(-P), D / dz ** 2 * bern(P)       # flux i -> i+1: dz (a n_i - b n_{i+1})
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i] -= a; A[i, i + 1] += b; A[i + 1, i] += a; A[i + 1, i + 1] -= b
    out = [sl.expm(A * t) @ np.ones(n) for t in times]
    return np.array([np.interp(z, zc, c) for c in out])


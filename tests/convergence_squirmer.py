"""
Effect of the numerical parameters on the squirmer-boundary tests of validate_squirmer.py.

The reference values of validate_squirmer.py are those of POINT singularities. fcm_c99 computes the flow of the
Gaussian multipoles of its images and averages it over the envelope of the cell, which differs from the point
result by a relative amount of order (a/h)^2: this is a property of the model, not a discretisation error.
The script separates the two by comparing the code also with a REGULARISED reference, the same image systems
for Gaussian multipoles averaged over a Gaussian envelope:
  - free surface: the mirror image of a Gaussian is a Gaussian, and the interaction of two Gaussians of width
    sigma is the Stokeslet regularised by a Gaussian of width sqrt(2) sigma (closed form, Maxey & Patel 2001);
  - no-slip wall: the image system of Blake (1971) averaged over source and target envelopes by a 3-point
    Gauss-Hermite rule in each direction (27 x 27 points).
For each case the code is run with two grid spacings (h = sigma and sigma/2) and two box widths (80a, 120a,
then extrapolated in 1/(Lx Ly)); the box-width error is shown by the single width 120a without extrapolation.

Run from fcm_c99/:  python3 tests/convergence_squirmer.py      (about 6 minutes on four cores)
Writes tests/work/squirmer/convergence_squirmer.json; figure: python3 doc/make_convergence_figure.py
"""
import os, sys, json, itertools
import numpy as np
from scipy.special import erf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validate_squirmer as vs

SIG = vs.SIG
S2 = np.sqrt(2) * SIG
RM = np.diag([1.0, 1.0, -1.0])


def G_reg(x, s=S2):
    """Stokeslet regularised by a Gaussian of width s (u = G F / 8 pi mu)."""
    r = np.linalg.norm(x); xh = x / r; I = np.eye(3); xi = r / (np.sqrt(2) * s)
    return ((I + np.outer(xh, xh)) * erf(xi)
            + (I - 3 * np.outer(xh, xh)) * ((s / r) ** 2 * erf(xi) - np.sqrt(2 / np.pi) * (s / r) * np.exp(-xi ** 2))) / r


GH = [(-np.sqrt(3) * SIG, 1 / 6), (0.0, 2 / 3), (np.sqrt(3) * SIG, 1 / 6)]
QUAD = [(np.array([a[0], b[0], c[0]]), a[1] * b[1] * c[1]) for a, b, c in itertools.product(GH, GH, GH)]


def wall_regularised(X, e, beta):
    S, q = vs.moments(e, beta)

    def vel_src(x):
        return sum(w * vs.image_velocity(vs.G_wall_image, x, X + d, S, q) for d, w in QUAD)

    def vel(x):
        return sum(w * vel_src(x + d) for d, w in QUAD)
    U = vel(X)
    J = np.column_stack([vs.d_src(vel, X, k, d=1e-2) for k in range(3)])
    return U, 0.5 * np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])


if __name__ == "__main__":
    e = vs.e
    rows = []
    for grid, hg in (("sigma", SIG), ("sigma/2", SIG / 2)):
        slab = dict(vs.slab, h=hg)
        for kind in ("wall", "free"):
            for beta in (1.0, -1.0):
                for hh in (3.0, 4.0, 6.0, 10.0):
                    z_of = (lambda H, hh=hh: hh) if kind == "wall" else (lambda H, hh=hh: hh if H is None else H - hh)
                    U, W, H = vs.boundary_motion("conv_%s_%s_b%g_h%g" % (kind, grid.replace("/", ""), beta, hh), z_of, beta, slab=slab)
                    A2, U2, W2, _ = vs.boundary_motion.raw[1]
                    X = np.array([40.3, 51.7, hh if kind == "wall" else H - hh])
                    if kind == "wall":
                        Up, Wp = vs.image_motion(vs.G_wall_image, X, e, beta)
                        Ur, Wr = wall_regularised(X, e, beta) if grid == "sigma" else (None, None)
                    else:
                        Up, Wp = vs.image_motion(lambda x, Y: vs.G_free_image(x, Y, H), X, e, beta)
                        Ur, Wr = vs.image_motion(lambda x, Y: G_reg(x - np.array([Y[0], Y[1], 2 * H - Y[2]])) @ RM, X, e, beta)
                    if Ur is None:   # regularised wall reference does not depend on the grid: reuse it
                        prev = [r for r in rows if r["kind"] == kind and r["beta"] == beta and r["h"] == hh][0]
                        Ur = np.array([0, 0, prev["Uz_reg"]]); Wr = np.array([0, -prev["dthdt_reg"], 0])
                    rows.append(dict(kind=kind, grid=grid, beta=beta, h=hh, Uz=float(U[2]), dthdt=float(-W[1]),
                                     Uz_120=float(U2[2]), dthdt_120=float(-W2[1]),
                                     Uz_point=float(Up[2]), dthdt_point=float(-Wp[1]),
                                     Uz_reg=float(Ur[2]), dthdt_reg=float(-Wr[1])))
                    q = rows[-1]
                    print("%-4s %-7s beta %+g h %4.1f: u_z %+.4e (point %+.4e, reg %+.4e); dth/dt %+.4e (point %+.4e, reg %+.4e)"
                          % (kind, grid, beta, hh, q["Uz"], q["Uz_point"], q["Uz_reg"], q["dthdt"], q["dthdt_point"], q["dthdt_reg"]), flush=True)
    json.dump(rows, open(os.path.join(vs.WORK, "convergence_squirmer.json"), "w"), indent=1)

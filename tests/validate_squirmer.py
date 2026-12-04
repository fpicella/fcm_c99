"""
Validation of the squirmer singularities of fcm_slab (stresslet S = 4 pi B2 (ee - I/3), source dipole q = (B1/3) e)
against analytical results, one solver call per configuration (mode = velocities, OpenMP build). Units: a = 1,
mu = 1, B1 = 3/2 (swimming speed U0 = 2 B1 / 3 = 1); beta = B2 / B1 (> 0: puller).

  1. Flow around one squirmer in a periodic cube (L = 96 a, grid h = sigma / 2), on the grid, against the exact flow of a spherical
     squirmer with the first two modes (Blake 1971), along, across and at 45 degrees to its axis.
  2. Squirmer near a no-slip wall: velocity and rotation rate induced by the wall, against the far field of the
     image system of Blake (1971) for the stresslet and the source dipole (for the stresslet, the closed forms of
     Berke et al. 2008: u_z = 3 B2 (1 - 3 sin^2 th) / (16 h^2), dth/dt = 3 B2 sin th cos th / (16 h^3)).
  3. Squirmer near a free surface: the same against the flow of the mirror-image singularities.

The wall- or surface-induced motion is U - U_isolated (the self-terms are those of an unbounded domain).
The reference values are those of point singularities; the code averages the image flow over the Gaussian
envelope, which adds a correction of relative order (a/h)^2.

Run from fcm_c99/:  python3 tests/validate_squirmer.py [BIN]
Writes tests/work/squirmer/validate_squirmer.json.
"""
import os, sys, subprocess, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = (sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1
       else os.environ.get("FCM_BIN", os.path.join(HERE, "..", "build_serial", "fcm_slab")))
WORK = os.path.join(HERE, "work", "squirmer"); os.makedirs(WORK, exist_ok=True)
SIG = 1 / np.sqrt(np.pi)
B1 = 1.5


def moments(e, beta):
    e = np.asarray(e, float); e = e / np.linalg.norm(e)
    return 4 * np.pi * beta * B1 * (np.outer(e, e) - np.eye(3) / 3), B1 / 3 * e


def solve(name, L, X, e, beta, keys):
    S, q = moments(e, beta)
    cfg = os.path.join(WORK, name + "_cfg.npz"); out = os.path.join(WORK, name + "_out.npz"); inp = os.path.join(WORK, name + ".in")
    np.savez(cfg, X=np.array([X], float), F=np.zeros((1, 3)), T=np.zeros((1, 3)), S=S[None], q=q[None])
    with open(inp, "w") as f:
        f.write("mode = velocities\nLx = %r\nLy = %r\nLz = %r\nconfig = %s\noutput = %s\nthreads = 4\n" % (L[0], L[1], L[2], cfg, out))
        for k, v in keys.items():
            f.write("%s = %s\n" % (k, v))
    subprocess.run([BIN, inp], check=True, stdout=subprocess.DEVNULL)
    return np.load(out), q


# ---------------------------------------------------------------- analytical results
def blake_flow(r, th, beta):
    """Blake (1971): flow around a spherical squirmer (modes B1, B2) in the laboratory frame, (u_r, u_theta)."""
    B2 = beta * B1
    P2 = (3 * np.cos(th) ** 2 - 1) / 2
    ur = 2 / 3 * B1 / r ** 3 * np.cos(th) + B2 * (1 / r ** 4 - 1 / r ** 2) * P2
    ut = B1 / (3 * r ** 3) * np.sin(th) + B2 / r ** 4 * np.sin(th) * np.cos(th)
    return ur, ut


def G0(r):
    R = np.linalg.norm(r); return np.eye(3) / R + np.outer(r, r) / R ** 3


def G_wall_image(x, X):
    """Image part of the Green's function of Blake (1971) for a no-slip wall z = 0 (u = G F / 8 pi), source at X."""
    h = X[2]; R = x - np.array([X[0], X[1], -h]); Rn = np.linalg.norm(R); I = np.eye(3)
    dP = np.zeros((3, 3))     # dP[i, k] = d/dR_k [h R_i / R^3 - delta_i3 / R - R_i R_3 / R^3]
    for i in range(3):
        for k in range(3):
            dP[i, k] = (h * (I[i, k] / Rn ** 3 - 3 * R[i] * R[k] / Rn ** 5) + I[i, 2] * R[k] / Rn ** 3
                        - ((I[i, k] * R[2] + R[i] * I[2, k]) / Rn ** 3 - 3 * R[i] * R[2] * R[k] / Rn ** 5))
    return -G0(R) + 2 * h * dP @ np.diag([1.0, 1.0, -1.0])


def G_free_image(x, X, H):
    """Image part for a free surface z = H: the mirror image of the singularity."""
    Rm = np.diag([1.0, 1.0, -1.0]); Xm = np.array([X[0], X[1], 2 * H - X[2]])
    return G0(x - Xm) @ Rm


def d_src(f, X, k, d=1e-3):
    v = np.zeros(3); v[k] = d
    return (-f(X + 2 * v) + 8 * f(X + v) - 8 * f(X - v) + f(X - 2 * v)) / (12 * d)


def image_velocity(Gimg, x, X, S, q):
    """Velocity at x induced by the boundary for a stresslet S (force density S_jk d_k Delta) and a source dipole q.
    Stresslet: u_i = -(1/8 pi) S_jk d/dX_k G_ij; source dipole: u = -(1/2) lap_X G . q (a potential dipole is
    -(1/2) times the Laplacian of the Stokeslet)."""
    u = np.zeros(3)
    for k in range(3):
        u -= d_src(lambda Y: Gimg(x, Y), X, k) @ S[:, k] / (8 * np.pi)
    lap = np.zeros((3, 3)); d = 1e-2
    for k in range(3):
        v = np.zeros(3); v[k] = d
        lap += (-Gimg(x, X + 2 * v) + 16 * Gimg(x, X + v) - 30 * Gimg(x, X) + 16 * Gimg(x, X - v) - Gimg(x, X - 2 * v)) / (12 * d * d)
    return u - 0.5 * lap @ q


def image_motion(Gimg, X, e, beta):
    S, q = moments(e, beta)
    U = image_velocity(Gimg, X, X, S, q)
    J = np.column_stack([d_src(lambda x: image_velocity(Gimg, x, X, S, q), X, k) for k in range(3)])
    Om = 0.5 * np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
    return U, Om


slab = dict(zsym=1, fft_grid=1, k0fix=1, noslip=1, h=SIG / 2)
th = np.radians(30.0)
e = np.array([np.cos(th), 0.0, np.sin(th)])          # tilted 30 degrees upwards
widths = (80.0, 120.0)


def boundary_motion(name, z_of, beta, slab=slab, widths=widths):
    """Wall- or surface-induced (U, Omega) of a squirmer, extrapolated in 1/(Lx Ly) from the two widths; also
    returns H and the raw values per width."""
    out = []
    for Lw in widths:
        o, q = solve("%s_L%g" % (name, Lw), (Lw, Lw, 160.0), [40.3, 51.7, z_of(None)], e, beta, slab)
        H = float(o["Lv"][2]) / 2
        if z_of(H) != z_of(None):      # depth below the free surface: redo at the right height
            o, q = solve("%s_L%g" % (name, Lw), (Lw, Lw, 160.0), [40.3, 51.7, z_of(H)], e, beta, slab)
        Lu = float(o["Lv"][0]) * float(o["Lv"][1])
        out.append((Lu, o["U"][0] - float(o["self_d"]) * q, o["W"][0], H))
    (A1, U1, W1, H), (A2, U2, W2, _) = out
    U = (U2 * A2 - U1 * A1) / (A2 - A1); W = (W2 * A2 - W1 * A1) / (A2 - A1)
    boundary_motion.raw = out
    return U, W, H



if __name__ == "__main__":
    res = {}
    # ---------------------------------------------------------------- 1. flow field in a periodic cube
    L = 96.0
    rows = []
    for beta in (1.0, 0.0, -1.0):
        o, _ = solve("field_probe", (L, L, L), [L / 2] * 3, [0, 0, 1], beta, dict(dump_grid=0, h=SIG / 2))
        h = float(o["h"]); c = np.array(o["Ns"]) // 2
        o, _ = solve("field_b%g" % beta, (L, L, L), list(c * h), [0, 0, 1], beta, dict(dump_grid=1, h=SIG / 2))
        os.remove(os.path.join(WORK, "field_b%g_out.npz" % beta))
        u = o["u"]
        for th_deg, (dx, dz) in ((0, (0, 1)), (45, (1, 1)), (90, (1, 0))):
            th = np.radians(th_deg)
            rh = np.array([np.sin(th), 0, np.cos(th)]); thh = np.array([np.cos(th), 0, -np.sin(th)])
            for m in range(2, 40):
                r = m * h * np.hypot(dx, dz)
                if r < 2.9 or r > 10.5:
                    continue
                v = u[:, c[0] + m * dx, c[1], c[2] + m * dz]
                ur, ut = blake_flow(r, th, beta)
                rows.append(dict(beta=beta, theta=th_deg, r=r, ur=float(v @ rh), ut=float(v @ thh), ur_exact=ur, ut_exact=ut,
                                 err=float(np.hypot(v @ rh - ur, v @ thh - ut) / np.hypot(ur, ut))))
    res["field"] = rows

    # ---------------------------------------------------------------- 2-3. wall and free surface
    # Slab 0 < z < 80, no-slip bottom, free top, grid h = sigma / 2 (at h = sigma, an off-grid stresslet has a
    # spurious self-rotation of about 1e-4, comparable with the wall-induced rotation at h = 10). In a periodic slab the stresslet drives a horizontal mean shear flow
    # of order S / (Lx Ly), which rotates and advects the cell; it vanishes in an unbounded layer. Each case is run in
    # two widths, L = 80 and 120, and extrapolated as Q(L) = Q_inf + c / L^2.
    rows_w, rows_f = [], []
    for beta in (1.0, -1.0):
        for hh in (3.0, 4.0, 6.0, 10.0):
            # no-slip wall at z = 0, swimmer at height hh, pointing away from the wall
            U, W, H = boundary_motion("wall_b%g_h%g" % (beta, hh), lambda H, hh=hh: hh, beta)
            Ue, We = image_motion(G_wall_image, np.array([40.3, 51.7, hh]), e, beta)
            rows_w.append(dict(beta=beta, h=hh, Uz=float(U[2]), Uz_exact=float(Ue[2]), Ux=float(U[0]), Ux_exact=float(Ue[0]),
                               dthdt=float(-W[1]), dthdt_exact=float(-We[1])))
            # free surface at z = H, swimmer at depth hh, pointing towards the surface
            U, W, H = boundary_motion("free_b%g_h%g" % (beta, hh), lambda H, hh=hh: hh if H is None else H - hh, beta)
            X = np.array([40.3, 51.7, H - hh])
            Ue, We = image_motion(lambda x, Y: G_free_image(x, Y, H), X, e, beta)
            rows_f.append(dict(beta=beta, h=hh, Uz=float(U[2]), Uz_exact=float(Ue[2]), Ux=float(U[0]), Ux_exact=float(Ue[0]),
                               dthdt=float(-W[1]), dthdt_exact=float(-We[1])))
    res["wall"] = rows_w
    res["free"] = rows_f
    json.dump(res, open(os.path.join(WORK, "validate_squirmer.json"), "w"), indent=1)

    print("1. flow around a squirmer (Blake 1971), 3a <= r <= 10a: max relative error |u - u_exact| / |u_exact|, max absolute error / U0")
    for beta in (1.0, 0.0, -1.0):
        for t in (0, 45, 90):
            sel = [q for q in res["field"] if q["beta"] == beta and q["theta"] == t]
            ab = max(np.hypot(q["ur"] - q["ur_exact"], q["ut"] - q["ut_exact"]) for q in sel)
            print("   beta = %+.0f, theta = %2d deg: %.2e  %.1e" % (beta, t, max(q["err"] for q in sel), ab))
    for key, title in (("wall", "2. no-slip wall (Blake 1971 image system)"), ("free", "3. free surface (mirror image)")):
        print(title + ", swimmer tilted 30 deg away from the wall / towards the surface:")
        for q in res[key]:
            print("   beta = %+.0f, h = %4.1f: u_z %+.3e (exact %+.3e), u_x %+.3e (%+.3e), dth/dt %+.3e (%+.3e)"
                  % (q["beta"], q["h"], q["Uz"], q["Uz_exact"], q["Ux"], q["Ux_exact"], q["dthdt"], q["dthdt_exact"]))

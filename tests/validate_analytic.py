"""
Validation of the Stokes solver of fcm_slab against classical analytical results (one solver call per
configuration, mode = velocities, OpenMP build). Lengths in units of the cell radius a, viscosity mu = 1,
mobilities normalised by the Stokes value 1/(6 pi mu a).

  1. Hasimoto (1959): one sphere pulled by a force in a triply periodic cube of side L.
  2. Brenner (1961), no-slip wall: sphere moving normal to a rigid plane, centre at distance d.
  3. Brenner (1961), free surface: sphere moving normal to a plane free (shear-free) surface.
  4. Batchelor (1976): two equal spheres pulled by the same force, along and across their line of centres.

Cases 1 and 4 test the triply periodic Fourier solver (class FCM); cases 2 and 3 the half-domain slab
solver used in the production runs (class FCMSlab, zsym = 1), with its mirror images and wall correction.
The force-coupling method resolves only the force monopole here (no induced stresslet), so the near-field
errors in cases 2-4 are those of the method, not of the implementation; they decay with the gap.

Run from fcm_c99/:  python3 tests/validate_analytic.py [BIN]
Writes tests/work/validate/validate_analytic.json and prints a summary table.
"""
import os, sys, subprocess, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "build_serial", "fcm_slab")
WORK = os.path.join(HERE, "work", "validate"); os.makedirs(WORK, exist_ok=True)
SIX_PI = 6 * np.pi


def solve(name, L, X, F, keys):
    """One solver call: cells at X with forces F (no torque, stresslet or source dipole)."""
    n = len(X)
    cfg = os.path.join(WORK, name + "_cfg.npz"); out = os.path.join(WORK, name + "_out.npz")
    inp = os.path.join(WORK, name + ".in")
    np.savez(cfg, X=np.asarray(X, float), F=np.asarray(F, float), T=np.zeros((n, 3)),
             S=np.zeros((n, 3, 3)), q=np.zeros((n, 3)))
    with open(inp, "w") as f:
        f.write("mode = velocities\nLx = %r\nLy = %r\nLz = %r\nconfig = %s\noutput = %s\nthreads = 4\n"
                % (L[0], L[1], L[2], cfg, out))
        for k, v in keys.items():
            f.write("%s = %s\n" % (k, v))
    subprocess.run([BIN, inp], check=True, stdout=subprocess.DEVNULL)
    return np.load(out)


# ---------------------------------------------------------------- analytical results
def hasimoto(L):
    """Hasimoto (1959): mobility of a simple cubic array of spheres, U 6 pi mu a / F (volume fraction c)."""
    x = 1.0 / L
    return 1 - 2.837297 * x + 4.19 * x ** 3 - 27.4 * x ** 6


def brenner_wall(d):
    """Brenner (1961), rigid plane: drag correction lambda = F / (6 pi mu a U), centre at distance d."""
    al = np.arccosh(d); s = 0.0
    for n in range(1, 400):
        if (2 * n + 1) * al > 600:
            break
        num = 2 * np.sinh((2 * n + 1) * al) + (2 * n + 1) * np.sinh(2 * al)
        den = 4 * np.sinh((n + 0.5) * al) ** 2 - (2 * n + 1) ** 2 * np.sinh(al) ** 2
        s += n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (num / den - 1)
    return 4.0 / 3.0 * np.sinh(al) * s


def brenner_free(d):
    """Brenner (1961), plane free surface: drag correction lambda, centre at distance d."""
    al = np.arccosh(d); s = 0.0
    for n in range(1, 400):
        if (2 * n + 1) * al > 600:
            break
        num = 4 * np.cosh((n + 0.5) * al) ** 2 + (2 * n + 1) ** 2 * np.sinh(al) ** 2
        den = 2 * np.sinh((2 * n + 1) * al) - (2 * n + 1) * np.sinh(2 * al)
        s += n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (num / den - 1)
    return 4.0 / 3.0 * np.sinh(al) * s


def batchelor(r):
    """Batchelor (1976) far-field mobility functions of two equal spheres, centre distance r (in a).
    Sedimentation velocity of the pair, U 6 pi mu a / F, along (A) and across (B) the line of centres:
    A11 + A12 and B11 + B12; the neglected terms are O(r^-6) along and O(r^-7) across the line."""
    A11 = 1 - 15 / (4 * r ** 4)
    A12 = 3 / (2 * r) - 1 / r ** 3
    B11 = 1 - 17 / (16 * r ** 6)
    B12 = 3 / (4 * r) + 1 / (2 * r ** 3)
    return A11 + A12, B11 + B12


res = {}

# ---------------------------------------------------------------- 1. Hasimoto, periodic cube
rows = []
for L in (8.0, 12.0, 16.0, 24.0, 32.0, 48.0):
    o = solve("hasi_%g" % L, (L, L, L), [[0.31 * L, 0.47 * L, 0.53 * L]], [[0, 0, 1.0]], {})
    mob = float(o["U"][0, 2]) * SIX_PI
    Lu = float(o["Lv"][0])
    rows.append(dict(L=Lu, fcm=mob, exact=hasimoto(Lu), rel_err=mob / hasimoto(Lu) - 1))
res["hasimoto"] = rows

# ---------------------------------------------------------------- 2-3. Brenner, wall and free surface
# Wide slab (160 x 160, depth 80): lateral periodic images are screened by the walls.
Lb = (160.0, 160.0, 160.0)
slab = dict(zsym=1, fft_grid=1, k0fix=1)
rows_w, rows_f = [], []
for d in (1.5, 2.0, 3.0, 4.0, 6.0, 10.0):
    # no-slip bottom, stress-free top: sphere at height d above the wall, pushed down
    o = solve("wall_%g" % d, Lb, [[40.3, 51.7, d]], [[0, 0, -1.0]], dict(slab, noslip=1))
    U = float(o["U"][0, 2]) + float(o["self_t"]) - 1 / SIX_PI          # replace the Gaussian self-term by Stokes
    mob = -U * SIX_PI
    rows_w.append(dict(d=d, fcm=mob, exact=1 / brenner_wall(d), rel_err=mob * brenner_wall(d) - 1))
    # same slab, sphere at depth d below the free surface z = H, pushed up towards it
    H = float(o["Lv"][2]) / 2
    o = solve("free_%g" % d, Lb, [[40.3, 51.7, H - d]], [[0, 0, 1.0]], dict(slab, noslip=1))
    U = float(o["U"][0, 2]) - float(o["self_t"]) + 1 / SIX_PI
    mob = U * SIX_PI
    rows_f.append(dict(d=d, fcm=mob, exact=1 / brenner_free(d), rel_err=mob * brenner_free(d) - 1))
res["brenner_wall"] = rows_w
res["brenner_free"] = rows_f

# ---------------------------------------------------------------- 4. Batchelor, sedimenting pair
# Pair in a periodic cube. The velocity of sphere 1 is its velocity alone in the same box (self-term and its
# own images, measured) plus the flow of sphere 2 and of its periodic images. The images of sphere 2 add the
# regular part of the periodic Green function, -2.837297 a / L to leading order (Hasimoto 1959), which is
# removed; the next correction is O(r^2 a / L^3), below 1e-4 here.
Lp = 96.0
o1 = solve("pair_single", (Lp, Lp, Lp), [[Lp / 2, Lp / 2, Lp / 2]], [[0, 0, 1.0]], {})
u1 = float(o1["U"][0, 2])
rows = []
for r in (2.5, 3.0, 4.0, 6.0, 10.0):
    c = np.array([Lp / 2 + 0.17, Lp / 2 - 0.23, Lp / 2 + 0.11])
    oA = solve("pairA_%g" % r, (Lp, Lp, Lp), [c - [0, 0, r / 2], c + [0, 0, r / 2]], [[0, 0, 1.0]] * 2, {})
    oB = solve("pairB_%g" % r, (Lp, Lp, Lp), [c - [r / 2, 0, 0], c + [r / 2, 0, 0]], [[0, 0, 1.0]] * 2, {})
    # pair velocity = isolated (Stokes) velocity + the interaction measured on the grid
    Lu = float(oA["Lv"][0])
    A = 1 + (float(oA["U"][0, 2]) - u1) * SIX_PI + 2.837297 / Lu
    B = 1 + (float(oB["U"][0, 2]) - u1) * SIX_PI + 2.837297 / Lu
    Ae, Be = batchelor(r)
    rows.append(dict(r=r, along=A, along_exact=Ae, along_err=A / Ae - 1, across=B, across_exact=Be, across_err=B / Be - 1))
res["batchelor"] = rows

json.dump(res, open(os.path.join(WORK, "validate_analytic.json"), "w"), indent=1)

print("1. Hasimoto (1959), one sphere in a periodic cube: U 6 pi mu a / F")
for q in res["hasimoto"]:
    print("   L = %5.1f a: FCM %.5f, exact %.5f, error %+.2f%%" % (q["L"], q["fcm"], q["exact"], 100 * q["rel_err"]))
for key, title in (("brenner_wall", "2. Brenner (1961), rigid wall"), ("brenner_free", "3. Brenner (1961), free surface")):
    print(title + ", motion normal to the plane: U 6 pi mu a / F")
    for q in res[key]:
        print("   d = %4.1f a: FCM %.4f, exact %.4f, error %+.2f%%" % (q["d"], q["fcm"], q["exact"], 100 * q["rel_err"]))
print("4. Batchelor (1976), two spheres under equal forces: U 6 pi mu a / F")
for q in res["batchelor"]:
    print("   r = %4.1f a: along FCM %.4f exact %.4f (%+.2f%%); across FCM %.4f exact %.4f (%+.2f%%)"
          % (q["r"], q["along"], q["along_exact"], 100 * q["along_err"], q["across"], q["across_exact"], 100 * q["across_err"]))

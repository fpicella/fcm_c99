"""
Limit of the force-coupling method near contact: one sphere pulled normal to a no-slip wall, centre at
distance d, down to a gap of 0.02a, for three widths sigma of the Gaussian envelope (grid h = sigma,
P = 4), against the exact solution of Brenner (1961). Same set-up as case 2 of tests/validate_analytic.py
(force monopole only, Gaussian self-term replaced by the Stokes mobility, slab of 160a x 160a x 80a). The
standard width sigma = a/sqrt(pi) is also run on a grid twice finer (h = sigma/2).

The exact mobility vanishes like the gap (lubrication); the envelope cannot resolve a gap smaller than its
width, so the computed mobility stays finite at contact whatever sigma.

Run from fcm_c99/:  python3 tests/validate_contact.py [BIN]   (a few minutes on four cores)
Writes tests/work/validate/validate_contact.json and prints a summary table.
"""
import os, sys, subprocess, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "build_serial", "fcm_slab")
WORK = os.path.join(HERE, "work", "validate"); os.makedirs(WORK, exist_ok=True)
SIX_PI = 6 * np.pi


def solve(name, L, X, F, keys):
    """One solver call (as in tests/validate_analytic.py): cells at X with forces F."""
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


def brenner_wall(d):
    """Brenner (1961), rigid plane: drag correction lambda = F / (6 pi mu a U), centre at distance d."""
    al = np.arccosh(d); s = 0.0
    for n in range(1, 2000):
        if (2 * n + 1) * al > 600:
            break
        num = 2 * np.sinh((2 * n + 1) * al) + (2 * n + 1) * np.sinh(2 * al)
        den = 4 * np.sinh((n + 0.5) * al) ** 2 - (2 * n + 1) ** 2 * np.sinh(al) ** 2
        s += n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (num / den - 1)
    return 4.0 / 3.0 * np.sinh(al) * s

SIGMAS = (0.5 / np.sqrt(np.pi), 1 / np.sqrt(np.pi), 2 / np.sqrt(np.pi))
DS = (1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0)
Lb = (160.0, 160.0, 160.0)
CASES = [(s, s) for s in SIGMAS] + [(SIGMAS[1], SIGMAS[1] / 2)]      # (sigma, h)
slab = dict(zsym=1, fft_grid=1, k0fix=1, noslip=1)

res = dict(box=Lb, rows=[])
for s, h in CASES:
    for d in DS:
        o = solve("contact_%.3f_%.3f_%g" % (s, h, d), Lb, [[40.3, 51.7, d]], [[0, 0, -1.0]],
                  dict(slab, sigma="%.17g" % s, h="%.17g" % h))
        U = float(o["U"][0, 2]) + float(o["self_t"]) - 1 / SIX_PI      # replace the Gaussian self-term by Stokes
        mob = -U * SIX_PI
        lam = brenner_wall(d)
        res["rows"].append(dict(sigma=s, h=float(o["h"]), d=d, fcm=mob, exact=1 / lam, rel_err=mob * lam - 1))
        print("sigma = %.3fa, h = %.3fa, d = %5.2fa: fcm_c99 %.4f, Brenner %.4f, ratio %.3f" % (s, h, d, mob, 1 / lam, mob * lam),
              flush=True)

json.dump(res, open(os.path.join(WORK, "validate_contact.json"), "w"), indent=1)

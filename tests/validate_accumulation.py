"""
Accumulation of gyrotactic cells under the free surface, against the equilibrium profile of the continuum model
(Pedley & Kessler; Ghorai & Hill 1999, eq. 21).

Runs examples/accumulation_xz.in, 458 cells, with hydrodynamic interactions (T = 1500 a/U0), without them
(nohydro = 1, T = 6000 a/U0) and without them at a quarter of the concentration (phi = 0.005, T = 20000 a/U0), unless
the run folders exist. The continuum model of Pedley & Kessler used by Ghorai & Hill (1999) has the upswimming
speed W_c = U0 <cos phi> - Vs and the vertical diffusivity D of generalised Taylor dispersion (tools/fcm_theory.py,
with the rotational diffusivity of the time scheme); its equilibrium is their eq. (21),
  n(z) / n_mean = (Lambda / l) exp((z - z0) / l) / (exp(Lambda / l) - 1),   Lambda = z1 - z0,   l = D / W_c,
and the same model gives n(z, t) from a uniform start (drift_diffusion). The exact far-field decay length of the
particle model differs from D / W_c by the finite persistence length U0 tau of the swimmers.
z0 = 0.9 a and z1 = H - 0.9 a bound the cell centres (steric repulsion from the planes). Within a persistence
length of the planes the drift-diffusion description does not hold, so the profiles are compared in the bulk,
10a < z < H - 10a: decay length fitted there (maximum likelihood, error from 8 blocks in time), and profile shape with the amplitude matched there. The mean height
of the cells is compared in time with that of the continuum model.

Run from fcm_c99/:  python3 tests/validate_accumulation.py      (about 20 minutes on four cores, mostly the run with hydrodynamics)
Writes tests/work/accumulation/validate_accumulation.json; figure: python3 doc/make_accumulation_figure.py
"""
import os, sys, json, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from fcm_post import load_run                                     # noqa: E402
from fcm_theory import mean_and_diffusivity, decay_length_exact, profile_GH, effective_Dr, drift_diffusion   # noqa: E402

BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build_serial", "fcm_slab")
INP = os.path.join(ROOT, "examples", "accumulation_xz.in")
RUNS = {"hydro": os.path.join(ROOT, "runs", "accumulation_xz"), "nohydro": os.path.join(ROOT, "runs", "accumulation_xz_nohydro"),
        "dilute": os.path.join(ROOT, "runs", "accumulation_xz_dilute")}
EXTRA = {"hydro": [], "nohydro": ["nohydro=1", "T=6000"], "dilute": ["nohydro=1", "T=20000", "phi=0.005", "every=1000"]}
WORK = os.path.join(HERE, "work", "accumulation"); os.makedirs(WORK, exist_ok=True)
T_EQ = {"nohydro": 2000.0, "dilute": 2000.0, "hydro": 1000.0}; DZ = 2.0; TIMES = (0, 100, 200, 400, 800, 1500)

for key, run in RUNS.items():
    if not os.path.exists(os.path.join(run, "run.npz")):
        print("running", key, "->", run, flush=True)
        subprocess.run([BIN, INP, "out=" + run] + EXTRA[key], check=True, stdout=subprocess.DEVNULL, cwd=ROOT)

p = load_run(RUNS["hydro"])["p"]
B, Dr, Vs, H = p["B"], p["Dr"], p["vs"], float(p["H_used"])
Dre = effective_Dr(Dr, p["dt"])                                   # rotational diffusivity of the time scheme
m, D, tau = mean_and_diffusivity(B, Dre)
Wc = m - Vs
l_gh, l_ex = D / Wc, decay_length_exact(B, Dre, Vs)
z0, z1 = 0.9, H - 0.9
res = dict(B=B, Dr=Dr, Dr_eff=Dre, dt=p["dt"], Vs=Vs, H=H, mean_cos=m, D=D, tau=tau, Wc=Wc, l_GH=l_gh, l_exact=l_ex, z0=z0, z1=z1)
nb = int(round((z1 - z0) / DZ)); edges = np.linspace(z0, z1, nb + 1); zc = 0.5 * (edges[1:] + edges[:-1])   # bins fill [z0, z1]
res["z"] = zc.tolist()
NBLOCK = 8


def fit_decay(zs, A, B):
    """maximum-likelihood decay length of a density ~ exp(z / l) on A < z < B, from the samples zs in that range."""
    from scipy.optimize import brentq
    x = zs[(zs > A) & (zs < B)] - A; L = B - A
    mean = lambda k: L / 2 if abs(k) < 1e-9 else L / (1 - np.exp(-k * L)) - 1 / k
    return float(1 / brentq(lambda k: mean(k) - x.mean(), -2.0, 2.0))


zf = np.linspace(z0, z1, 600)
tc = np.arange(0.0, 2000.1, 10.0); nc = drift_diffusion(zf, z0, z1, D, Wc, tc)   # continuum model in time
zbar_c = (nc * zf).sum(1) / nc.sum(1)
res["continuum"] = dict(t=tc.tolist(), zbar=zbar_c.tolist())
for key, run in RUNS.items():
    R = load_run(run); t = R["t"]; Z = R["snaps"][:, :, 2]
    prof = lambda sel: (np.histogram(Z[sel].ravel(), edges)[0] / (sel.sum() * Z.shape[1] / nb)).tolist()
    win = {tt: abs(t - tt) <= 25.0 for tt in TIMES if tt <= t[-1]}
    res[key] = dict(N=int(Z.shape[1]), phi=float(R["p"]["phi"]), T_eq=T_EQ[key], n_eq=prof(t >= T_EQ[key]),
                    t=t.tolist(), zbar=Z.mean(1).tolist(),
                    n_t={("%g" % tt): prof(sel) for tt, sel in win.items()},
                    n_t_continuum={("%g" % tt): drift_diffusion(zc, z0, z1, D, Wc, t[sel]).mean(0).tolist() for tt, sel in win.items()})
    n = np.array(res[key]["n_eq"]); k = (zc > 10) & (zc < H - 10)
    eq = np.where(t >= T_EQ[key])[0]; blocks = np.array_split(eq, NBLOCK)
    res[key]["l_fit"] = fit_decay(Z[eq].ravel(), 10.0, H - 10.0)        # maximum likelihood on 10a < z < H - 10a
    lb = [fit_decay(Z[b].ravel(), 10.0, H - 10.0) for b in blocks]      # error from blocks in time
    res[key]["l_fit_err"] = float(np.std(lb, ddof=1) / np.sqrt(NBLOCK))
    for name, l in (("exact", l_ex), ("GH", l_gh)):
        ref = profile_GH(zc, z0, z1, l); c = n[k].sum() / ref[k].sum()    # amplitude matched in the bulk
        res[key]["amp_" + name] = float(c)
        res[key]["max_rel_diff_bulk_" + name] = float(np.max(abs(n[k] / (c * ref[k]) - 1)))
    s_ = t <= 600                                                      # rise of the cells, before equilibrium
    res[key]["max_diff_zbar_transient"] = float(np.max(abs(Z.mean(1)[s_] - np.interp(t[s_], tc, zbar_c))))
    res[key]["zbar_eq"] = float(Z.mean(1)[t >= T_EQ[key]].mean())
res["continuum"]["zbar_eq"] = float(zbar_c[-1])
json.dump(res, open(os.path.join(WORK, "validate_accumulation.json"), "w"), indent=1)
print("Dr = %g, dt = %g: effective Dr of the scheme %.4f" % (Dr, p["dt"], Dre))
print("<cos phi> = %.4f, D = %.4f a U0, tau = %.2f a/U0, W_c = %.4f U0" % (m, D, tau, Wc))
print("decay length: continuum D/W_c (Ghorai & Hill eq. 21) %.2f a; exact for the particle model %.2f a" % (l_gh, l_ex))
print("mean height at equilibrium: continuum %.2f a" % res["continuum"]["zbar_eq"])
for key in RUNS:
    print("%-8s N = %d: decay length fitted on 10a < z < H - 10a, t >= %.0f: %.2f +- %.2f a; bulk profile against eq. 21 (amplitude"
          " matched in the bulk): max difference %.3f with the exact length, %.3f with D/W_c; mean height: max difference"
          " with the continuum model for t <= 600 %.2f a, equilibrium %.2f a"
          % (key, res[key]["N"], T_EQ[key], res[key]["l_fit"], res[key]["l_fit_err"], res[key]["max_rel_diff_bulk_exact"],
             res[key]["max_rel_diff_bulk_GH"], res[key]["max_diff_zbar_transient"], res[key]["zbar_eq"]))

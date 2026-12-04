"""
Test of noslip_top (no-slip bottom and no-slip lid), with the OpenMP build (build_serial/fcm_slab, velocities mode).
1. Wall conditions on the grid: u, v, w on z = 0 and z = H, against the bulk velocity.
2. Mirror symmetry: cells at (x, y, z) with moments (F, T, S, q) and the mirrored cells at (x, y, H - z) with
   (R F, -R T, R S R, R q) must give mirrored velocities (R U, -R W).
3. Brenner (1961): a sphere driven toward the lid (and, for comparison, toward the bottom), perpendicular
   mobility against the exact single-wall series. The far wall (34-76 a away) is screened by the near no-slip wall
   (the sphere + its wall image decay as 1/r^3), so it changes the mobility by < 0.1% here (checked: H = 40 vs 80).
Run from fcm_c99/: python3 tests/test_lid.py
"""
import os, subprocess, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "..", "build_serial", "fcm_slab")
WORK = os.path.join(HERE, "work", "lid"); os.makedirs(WORK, exist_ok=True)
R = np.array([1.0, 1.0, -1.0])


def run(name, L, X, F, T, S, q, top=True, dump=False, extra=""):
    cfg = os.path.join(WORK, name + "_cfg.npz"); out = os.path.join(WORK, name + "_out.npz"); inp = os.path.join(WORK, name + ".in")
    np.savez(cfg, X=X, F=F, T=T, S=S, q=q)
    open(inp, "w").write("mode = velocities\nLx = %r\nLy = %r\nLz = %r\nnoslip = 1\nnoslip_top = %d\nzsym = 1\nfft_grid = 1\n"
                         "k0fix = 1\nconfig = %s\noutput = %s\ndump_grid = %d\nthreads = 2\n%s"
                         % (L[0], L[1], L[2], top, cfg, out, dump, extra))
    subprocess.run([BIN, inp], check=True, stdout=subprocess.DEVNULL)
    return np.load(out)


def brenner(d):
    """Brenner 1961 correction lambda (drag / 6 pi mu a U) for a sphere moving normal to a no-slip plane, centre at d (a = 1)."""
    al = np.arccosh(d); s = 0.0
    for n in range(1, 400):
        if (2 * n + 1) * al > 600:
            break
        num = 2 * np.sinh((2 * n + 1) * al) + (2 * n + 1) * np.sinh(2 * al)
        den = 4 * np.sinh((n + 0.5) * al) ** 2 - (2 * n + 1) ** 2 * np.sinh(al) ** 2
        s += n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (num / den - 1)
    return 4.0 / 3.0 * np.sinh(al) * s


res = {}
# 1-2: random cells, small box
rng = np.random.default_rng(5)
L = (24.0, 20.0, 24.0)                      # doubled box: H = 12
n = 6
H = L[2] / 2
X = np.column_stack([rng.uniform(0, L[0], n), rng.uniform(0, L[1], n), rng.uniform(1.5, H - 1.5, n)])
F = rng.normal(size=(n, 3)); T = rng.normal(size=(n, 3)); e = rng.normal(size=(n, 3)); e /= np.linalg.norm(e, axis=1)[:, None]
S = 4 * np.pi * 0.7 * (e[:, :, None] * e[:, None, :] - np.eye(3) / 3); q = 0.5 * e
a = run("rand", L, X, F, T, S, q, dump=True)
u = a["u"]; Hs = float(a["Lv"][2]) / 2
bulk = np.abs(u).max()
res["wall_bottom_max"] = float(np.abs(u[:, :, :, 0]).max() / bulk)
res["wall_top_max"] = float(np.abs(u[:, :, :, -1]).max() / bulk)
b1 = run("rand_onewall", L, X, F, T, S, q, top=False, dump=True)
res["onewall_top_tangential_max"] = float(np.abs(b1["u"][:2, :, :, -1]).max() / bulk)
# mirror
Xm = X.copy(); Xm[:, 2] = Hs - X[:, 2]
b = run("rand_mirror", L, Xm, F * R, -T * R, S * R[None, :, None] * R[None, None, :], q * R)
res["mirror_U"] = float(np.abs(b["U"] - a["U"] * R).max() / np.abs(a["U"]).max())
res["mirror_W"] = float(np.abs(b["W"] - (-a["W"] * R)).max() / np.abs(a["W"]).max())
# the same with a wider stencil (P = 7): the residual above is the Gaussian cut-off at 3.5-4.5 sigma
a7 = run("rand_P7", L, X, F, T, S, q, extra="P = 7\n"); b7 = run("rand_mirror_P7", L, Xm, F * R, -T * R, S * R[None, :, None] * R[None, None, :], q * R, extra="P = 7\n")
res["mirror_U_P7"] = float(np.abs(b7["U"] - a7["U"] * R).max() / np.abs(a7["U"]).max())
res["mirror_W_P7"] = float(np.abs(b7["W"] - (-a7["W"] * R)).max() / np.abs(a7["W"]).max())

# 3: Brenner, wide box so lateral images are screened by the walls
Lb = (160.0, 160.0, 160.0)
rows = []
for d in (1.5, 2.0, 3.0, 4.0, 6.0, 10.0):
    Z = np.zeros((1, 3)); S0 = np.zeros((1, 3, 3))
    for where in ("lid", "bottom"):
        Hb = Lb[2] / 2
        z = Hb - d if where == "lid" else d
        Fz = 1.0 if where == "lid" else -1.0
        o = run("bren_%s_%g" % (where, d), Lb, np.array([[40.3, 51.7, z]]), np.array([[0, 0, Fz]]), Z, S0, Z, top=True)
        Hb = float(o["Lv"][2]) / 2
        Uz = o["U"][0, 2] - float(o["self_t"]) * Fz + Fz / (6 * np.pi)
        mob = Uz * 6 * np.pi / Fz
        lam = brenner(d)
        rows.append(dict(wall=where, d=d, fcm=float(mob), brenner=float(1 / lam), rel_err=float(mob * lam - 1)))
res["brenner"] = rows
json.dump(res, open(os.path.join(WORK, "test_lid.json"), "w"), indent=1)
print("wall conditions (max |u| on the wall / max |u|): bottom %.1e, lid %.1e; one-wall run, tangential at the free top %.2f"
      % (res["wall_bottom_max"], res["wall_top_max"], res["onewall_top_tangential_max"]))
print("mirror symmetry: U %.1e, W %.1e (P = 7: U %.1e, W %.1e)" % (res["mirror_U"], res["mirror_W"], res["mirror_U_P7"], res["mirror_W_P7"]))
print("Brenner, perpendicular mobility U / (F / 6 pi mu a):")
for r in rows:
    print("  %-6s d = %4.1f a: FCM %.4f, Brenner %.4f, error %+.1f%%" % (r["wall"], r["d"], r["fcm"], r["brenner"], 100 * r["rel_err"]))

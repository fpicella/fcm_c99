"""
Stage 1 checks of the widened hydrodynamic envelope (a_eff) in fcm_slab, run mode (the production code path).
Every case runs for a_eff = 1, 2, 3 in the same box; the slab is mirrored at z = 0 and z = H (free-slip planes,
noslip = 0) and periodic in x, y, so the boundary corrections are the same for all widths. Boxes have Lx = 2H, so
the doubled domain is a cube and the grid never stretches the box (the cell count then matches the init file).

  sink    one non-swimming cell (passive, vs = 0.2) in the middle of a 96 x 96 x 48 slab: sinking speed
  turn    one bottom-heavy cell (B = 40, Dr = 0, vs = 0, not swimming) starting horizontal: e_z(t) against
          tan(theta/2) = tan(theta0/2) exp(-t / (2B))
  pair    two pullers (beta = 1, B = 0, Dr = 0, free to rotate) swimming in opposite directions along x, lateral
          offset d = 2 + gap: net lateral deflection and turn after they pass
  cloud   1000 non-swimming cells in a sphere of radius 25 (vs = 0.01), 240 x 240 x 120 slab: cloud speed and shape vs time

Usage: python3 aeff_stage1.py BIN WORKDIR [threads]   (writes WORKDIR/<case>_aeff<k>/ and figures in WORKDIR)
"""
import os, sys, subprocess, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
_v = matplotlib.colormaps["viridis"]
COLORS = [_v(0.28), _v(0.60)]          # viridis samples, as plotstyle.py (diagnostic figures, plain text labels)

BIN, WD = sys.argv[1], sys.argv[2]
TH = int(sys.argv[3]) if len(sys.argv) > 3 else 16
AE = [1.0, 2.0, 3.0]
COL = {1.0: "k", 2.0: COLORS[0], 3.0: COLORS[1]}
os.makedirs(WD, exist_ok=True)


def phi_for(n, L, H):
    return n * (4.0 / 3 * np.pi) / (L * L * H)


def run(name, kv, X=None, e=None):
    d = os.path.join(WD, name)
    if os.path.exists(os.path.join(d, "run.npz")) and json.load(open(os.path.join(d, "params.json"))).get("T") == kv["T"]:
        pass
    else:
        os.makedirs(d, exist_ok=True)
        if X is not None:
            np.savez(os.path.join(d, "init.npz"), X=np.asarray(X, float), e=np.asarray(e, float))
            kv = dict(kv, init=os.path.join(d, "init.npz"))
        inp = os.path.join(d, "run.in")
        with open(inp, "w") as f:
            for k, v in kv.items(): f.write("%s = %s\n" % (k, v))
            f.write("out = %s\nthreads = %d\nzsym = 1\nk0fix = 1\nfft_grid = 1\nplan = measure\n" % (d, TH))
        with open(os.path.join(d, "log.txt"), "w") as lg:
            subprocess.run([BIN, inp], stdout=lg, stderr=subprocess.STDOUT, check=True)
    r = np.load(os.path.join(d, "run.npz"))
    tail = open(os.path.join(d, "log.txt")).read().strip().splitlines()[-1]
    sps = float(tail.split("(")[1].split(" s/step")[0]) if tail.startswith("done") else np.nan
    return r["log"][:, 0], r["snaps"].astype(float), sps


def common(T, every, dt=0.25):
    return dict(T=T, dt=dt, every=every, Dr=0, noslip=0, checkpoint_every=0)


out = {}
# ---------------------------------------------------------------- (i) sinking
L = 96.0
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
res = {}
for a in AE:
    t, S, sps = run("sink_aeff%d" % a, dict(common(4, 4), Lx=L, H=L / 2, phi=0.01, cell="%g %g %g 1 0 0" % (L / 2, L / 2, L / 4),
                                         vs=0.2, B=0, passive=1, a_eff=a))
    z = S[:, 0, 2]; v = np.gradient(z, t)
    res[a] = -np.polyfit(t, z, 1)[0]
    ax[0].plot(t, z - z[0], "o-", color=COL[a], label="a_eff = %g: V = %.5f" % (a, res[a]))
ax[0].set_xlabel("t (a/U0)"); ax[0].set_ylabel("z - z0 (a)"); ax[0].legend()
ax[0].set_title("one passive cell, 96 x 96 x 48 slab, V_sed (isolated) = 0.2")
ax[1].bar([str(int(a)) for a in AE], [100 * (res[a] / res[1.0] - 1) for a in AE], color=[COL[a] for a in AE])
ax[1].axhline(1, ls=":", c="gray"); ax[1].axhline(-1, ls=":", c="gray")
ax[1].set_xlabel("a_eff (a)"); ax[1].set_ylabel("V / V(a_eff = 1) - 1  (%)"); ax[1].set_title("sinking speed vs a_eff (1% band dotted)")
fig.tight_layout(); fig.savefig(os.path.join(WD, "check1_sinking.png"), dpi=120); plt.close(fig)
out["sink"] = {str(a): res[a] for a in AE}

# ---------------------------------------------------------------- (ii) gyrotactic reorientation
B = 40.0
fig, ax = plt.subplots(figsize=(6, 4))
tt = np.linspace(0, 160, 200); th = 2 * np.arctan(np.tan(np.pi / 4) * np.exp(-tt / (2 * B)))
ax.plot(tt, np.cos(th), "-", c="0.6", lw=6, alpha=.5, label="analytic, B = 40")
res = {}
for a in AE:
    t, S, sps = run("turn_aeff%d" % a, dict(common(160, 16), Lx=64, H=32, phi=0.01, cell="32 32 16 1 0 0",
                                          vs=0, B=B, passive=1, a_eff=a))
    ez = S[:, 0, 5]
    ref = np.cos(2 * np.arctan(np.exp(-t / (2 * B))))
    res[a] = float(np.abs(ez - ref).max())
    ax.plot(t, ez, "o", ms=4, color=COL[a], label="a_eff = %g (max error %.1e)" % (a, res[a]))
ax.set_xlabel("t (a/U0)"); ax.set_ylabel("e_z"); ax.legend(); ax.set_title("one bottom-heavy cell starting horizontal")
fig.tight_layout(); fig.savefig(os.path.join(WD, "check2_reorientation.png"), dpi=120); plt.close(fig)
out["turn"] = {str(a): res[a] for a in AE}

# ---------------------------------------------------------------- (iii) passing pair
gaps = [1, 2, 4, 6, 10]
Lp, Hp = 128.0, 64.0
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
res = {}
for a in AE:
    dy, dth = [], []
    for g in gaps:
        d = 2.0 + g
        X = [[Lp / 2 - 20, Lp / 2 - d / 2, Hp / 2], [Lp / 2 + 20, Lp / 2 + d / 2, Hp / 2]]
        e = [[1, 0, 0], [-1, 0, 0]]
        t, S, sps = run("pair_g%d_aeff%d" % (g, a), dict(common(40, 8), Lx=Lp, H=Hp, phi=phi_for(2, Lp, Hp),
                                                       vs=0, B=0, beta=1, a_eff=a), X, e)
        y = S[:, 0, 1]; ex, ey = S[-1, 0, 3], S[-1, 0, 4]
        dy.append(-(y[-1] - y[0]))   # positive = pushed away from the other cell (cell 0 sits at lower y)
        dth.append(np.degrees(np.arctan2(ey, ex)))
    res[a] = dict(dy=dy, dtheta=dth)
    ax[0].plot(gaps, dy, "o-", color=COL[a], label="a_eff = %g" % a)
    ax[1].plot(gaps, dth, "o-", color=COL[a], label="a_eff = %g" % a)
ax[0].axhline(0, c="k", lw=.5); ax[1].axhline(0, c="k", lw=.5)
ax[0].set_xlabel("surface gap (a)"); ax[0].set_ylabel("net lateral displacement, + = apart (a)")
ax[1].set_xlabel("surface gap (a)"); ax[1].set_ylabel("final heading change (deg)")
ax[0].set_title("two pullers passing head-on (x travel 40a each)"); ax[0].legend()
fig.tight_layout(); fig.savefig(os.path.join(WD, "check3_pair.png"), dpi=120); plt.close(fig)
out["pair"] = {str(a): res[a] for a in AE}

# ---------------------------------------------------------------- (iv) sinking cloud
rng = np.random.default_rng(1)
Rc, n = 25.0, 1000
P = []
while len(P) < n:
    p = rng.uniform(-Rc, Rc, 3)
    if np.linalg.norm(p) < Rc and all(np.linalg.norm(p - q) > 2.2 for q in P): P.append(p)
P = np.array(P)
Lc, Hc = 240.0, 120.0
X0 = P + [Lc / 2, Lc / 2, 80.0]
e0 = np.tile([0, 0, 1.0], (n, 1))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
res = {}
for a in AE:
    t, S, sps = run("cloud_aeff%d" % a, dict(common(60, 8), Lx=Lc, H=Hc, phi=phi_for(n, Lc, Hc), vs=0.01, B=0, passive=1,
                                           a_eff=a), X0, e0)
    zc = S[:, :, 2].mean(1)
    xy = S[:, :, :2] - S[:, :, :2].mean(1, keepdims=True)
    rh = np.sqrt((xy ** 2).sum(2).mean(1)); rv = np.sqrt(((S[:, :, 2] - zc[:, None]) ** 2).mean(1))
    V = -np.polyfit(t[t >= 10], zc[t >= 10], 1)[0]
    res[a] = dict(V=V, rh_end=rh[-1], rv_end=rv[-1], s_per_step=sps)
    ax[0].plot(t, zc - zc[0], color=COL[a], label="a_eff = %g: V = %.3f" % (a, V))
    ax[1].plot(t, rh, color=COL[a], label="horizontal, a_eff = %g" % a); ax[1].plot(t, rv, "--", color=COL[a])
    ax[2].scatter(S[-1, :, 0] - Lc / 2, S[-1, :, 2], s=2, color=COL[a], alpha=.5, label="a_eff = %g" % a)
ax[0].set_xlabel("t"); ax[0].set_ylabel("centroid z - z0 (a)"); ax[0].legend(); ax[0].set_title("1000 passive cells, R = 25a, vs = 0.01")
ax[1].set_xlabel("t"); ax[1].set_ylabel("rms radius (a); dashed: vertical"); ax[1].legend(fontsize=8); ax[1].set_title("cloud shape")
ax[2].set_xlabel("x (a)"); ax[2].set_ylabel("z (a)"); ax[2].set_aspect("equal"); ax[2].legend(fontsize=8); ax[2].set_title("side view at t = 60")
fig.tight_layout(); fig.savefig(os.path.join(WD, "check4_cloud.png"), dpi=120); plt.close(fig)
out["cloud"] = {str(a): res[a] for a in AE}
json.dump(out, open(os.path.join(WD, "stage1_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

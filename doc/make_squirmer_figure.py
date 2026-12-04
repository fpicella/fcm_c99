"""Squirmer validation figure of the user's guide and README (doc/fig_squirmer.pdf, .png): sketches and results.
Reads tests/work/squirmer/validate_squirmer.json, written by tests/validate_squirmer.py.
Run from fcm_c99/: python3 doc/make_squirmer_figure.py   (NO_TEX=1 to render without LaTeX)"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")
import plotstyle  # noqa: F401
import matplotlib.pyplot as plt
from plotstyle import COLORS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sketches  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "tests", "work", "squirmer", "validate_squirmer.json")))
B1 = 1.5
TEX = not os.environ.get("NO_TEX")


def blake(r, th, beta):
    B2 = beta * B1; P2 = (3 * np.cos(th) ** 2 - 1) / 2
    return 2 / 3 * B1 / r ** 3 * np.cos(th) + B2 * (1 / r ** 4 - 1 / r ** 2) * P2


fig = plt.figure(figsize=(7.0, 4.4))
gs = fig.add_gridspec(2, 3, height_ratios=(0.8, 1))
sk = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1:])]
sketches.squirmer_field(sk[0]); sketches.squirmer_boundaries(sk[1])
ax = [fig.add_subplot(gs[1, k]) for k in range(3)]
# (a) radial velocity along and across the axis, puller and pusher, |u_r| r^2
rc = np.linspace(2.8, 10.6, 200); errmax = [0.0]
for beta, col in ((1.0, COLORS[0]), (-1.0, COLORS[1])):
    for th, mk, ls in ((0, "o", "-"), (90, "s", "--")):
        sel = [q for q in R["field"] if q["beta"] == beta and q["theta"] == th]
        sel = sel[::3]                              # every third point, so that the analytical line shows
        ax[0].plot([q["r"] for q in sel], [q["ur"] * q["r"] ** 2 for q in sel], mk, c=col, ms=4.5, mfc="none", mew=1.0, zorder=2)
        ax[0].plot(rc, blake(rc, np.radians(th), beta) * rc ** 2, ls, c="k", lw=0.7, zorder=3)
        err = max(abs(q["ur"] / blake(q["r"], np.radians(th), beta) - 1) for q in R["field"] if q["beta"] == beta and q["theta"] == th)
        errmax[0] = max(errmax[0], err)
print("max. relative difference of u_r: %.2f %%" % (100 * errmax[0]))
ax[0].set_xlabel(r"$r/a$"); ax[0].set_ylabel(r"$u_rr^2/U_0a^2$")
# (b) drift and (c) rotation rate near the no-slip wall (circles, solid) and the free surface (squares, dashed)
for a, qty, p_ in ((ax[1], "Uz", 2), (ax[2], "dthdt", 3)):
    for key, mk, ls in (("wall", "o", "-"), ("free", "s", "--")):
        for beta, col in ((1.0, COLORS[0]), (-1.0, COLORS[1])):
            sel = [q for q in R[key] if q["beta"] == beta]
            h = np.array([q["h"] for q in sel])
            a.plot(h, [q[qty + "_exact"] * q["h"] ** p_ for q in sel], ls, c="k", lw=0.7, zorder=3)
            a.plot(h, [q[qty] * q["h"] ** p_ for q in sel], mk, c=col, ms=3.5, mfc="none")
    a.axhline(0, c="k", lw=0.4)
    a.set_xlabel(r"$d/a$")
ax[1].set_ylabel(r"$u_zd^2/U_0a^2$" if TEX else "u_z d^2")
ax[2].set_ylabel(r"$\dot\theta d^3/U_0a^2$" if TEX else "dth/dt d^3")
ax[0].plot([], [], "o", c=COLORS[0], ms=3.5, mfc="none", label=r"$\beta=1$")
ax[0].plot([], [], "o", c=COLORS[1], ms=3.5, mfc="none", label=r"$\beta=-1$")
ax[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.38), fontsize=7)
ax[2].plot([], [], "o-", c="k", lw=0.7, ms=3.5, mfc="none", label="wall")
ax[2].plot([], [], "s--", c="k", lw=0.7, ms=3.5, mfc="none", label="free surface")
ax[2].legend(loc="center right", bbox_to_anchor=(1.0, 0.62), fontsize=7)
fig.tight_layout(w_pad=0.8, h_pad=0.8)
sketches.label_row(fig, sk, "ab")
sketches.label_row(fig, ax, "cde")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "fig_squirmer." + ext), dpi=200, bbox_inches="tight", pad_inches=0.02)

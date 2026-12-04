"""Validation figure of the user's guide and README (doc/fig_validation.pdf, .png): sketches and results.
Reads tests/work/validate/validate_analytic.json, written by tests/validate_analytic.py.
Run from fcm_c99/: python3 doc/make_figures.py   (NO_TEX=1 to render without LaTeX)"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")
import plotstyle  # noqa: F401  (JFM-like style, viridis colours)
import matplotlib.pyplot as plt
from plotstyle import COLORS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sketches  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "tests", "work", "validate", "validate_analytic.json")))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))

# analytical curves (same formulas as tests/validate_analytic.py)
def brenner(d, free):
    al = np.arccosh(d); s = 0.0
    for n in range(1, 400):
        if (2 * n + 1) * al > 600:
            break
        if free:
            num = 4 * np.cosh((n + .5) * al) ** 2 + (2 * n + 1) ** 2 * np.sinh(al) ** 2
            den = 2 * np.sinh((2 * n + 1) * al) - (2 * n + 1) * np.sinh(2 * al)
        else:
            num = 2 * np.sinh((2 * n + 1) * al) + (2 * n + 1) * np.sinh(2 * al)
            den = 4 * np.sinh((n + .5) * al) ** 2 - (2 * n + 1) ** 2 * np.sinh(al) ** 2
        s += n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (num / den - 1)
    return 4 / 3 * np.sinh(al) * s

fig = plt.figure(figsize=(7.0, 4.3))
gs = fig.add_gridspec(2, 3, height_ratios=(0.8, 1))
sk = [fig.add_subplot(gs[0, k]) for k in range(3)]
ax = [fig.add_subplot(gs[1, k]) for k in range(3)]
for q, f in zip(sk, (sketches.hasimoto, sketches.brenner, sketches.pair)):
    f(q)
# (a) Hasimoto
L = np.array([q["L"] for q in R["hasimoto"]])
Lc = np.linspace(7, 52, 200)
ax[0].plot(1 / Lc, 1 - 2.837297 / Lc + 4.19 / Lc ** 3 - 27.4 / Lc ** 6, "-", c="0.55", lw=1.2, label="Hasimoto (1959)")
ax[0].plot(1 / L, [q["fcm"] for q in R["hasimoto"]], "o", c=COLORS[0], ms=4, mfc="none", label="fcm\\_c99")
ax[0].set_xlabel(r"$a/L$"); ax[0].set_ylabel(r"$6\pi\mu a\,U/F$")
ax[0].legend(loc="lower left", fontsize=7)
# (b) Brenner
dc = np.linspace(1.02, 11, 300)
ax[1].plot(dc, [1 / brenner(d, False) for d in dc], "-", c="0.55", lw=1.2, label="Brenner (1961)")
ax[1].plot(dc, [1 / brenner(d, True) for d in dc], "--", c="0.55", lw=1.2)
ax[1].plot([q["d"] for q in R["brenner_wall"]], [q["fcm"] for q in R["brenner_wall"]], "o", c=COLORS[0], ms=4, mfc="none", label="wall")
ax[1].plot([q["d"] for q in R["brenner_free"]], [q["fcm"] for q in R["brenner_free"]], "s", c=COLORS[1], ms=4, mfc="none", label="free surface")
ax[1].set_xlabel(r"$d/a$"); ax[1].set_ylabel(r"$6\pi\mu a\,U/F$"); ax[1].set_ylim(0, 1)
ax[1].legend(loc="lower right", fontsize=7)
# (c) Batchelor
rc = np.linspace(2.9, 11, 200)          # the far-field series is not meaningful closer
ax[2].plot(rc, 1 - 15 / (4 * rc ** 4) + 3 / (2 * rc) - 1 / rc ** 3, "-", c="0.55", lw=1.2, label="Batchelor (1976)")
ax[2].plot(rc, 1 - 17 / (16 * rc ** 6) + 3 / (4 * rc) + 1 / (2 * rc ** 3), "--", c="0.55", lw=1.2)
ax[2].plot([q["r"] for q in R["batchelor"]], [q["along"] for q in R["batchelor"]], "o", c=COLORS[0], ms=4, mfc="none", label="along")
ax[2].plot([q["r"] for q in R["batchelor"]], [q["across"] for q in R["batchelor"]], "s", c=COLORS[1], ms=4, mfc="none", label="across")
ax[2].set_xlabel(r"$r/a$"); ax[2].set_ylabel(r"$6\pi\mu a\,U/F$")
ax[2].legend(loc="upper right", fontsize=7)
fig.tight_layout(w_pad=1.0, h_pad=0.8)
sketches.label_row(fig, sk, "abc")
sketches.label_row(fig, ax, "def")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "fig_validation." + ext), dpi=200, bbox_inches="tight", pad_inches=0.02)

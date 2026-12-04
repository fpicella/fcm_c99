"""Figure of the effect of the numerical parameters on the squirmer-boundary tests (doc/fig_convergence.pdf, .png),
from tests/work/squirmer/convergence_squirmer.json (tests/convergence_squirmer.py).
Run from fcm_c99/:  python3 doc/make_convergence_figure.py"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from fcm_post import TEX, plt          # noqa: E402
from plotstyle import COLORS           # noqa: E402

R = json.load(open(os.path.join(HERE, "..", "tests", "work", "squirmer", "convergence_squirmer.json")))
hs = sorted({q["h"] for q in R})


def err(kind, grid, qty, ref, raw=False):
    """max over beta = +-1 of |Q_code / Q_ref - 1| at each h."""
    out = []
    for h in hs:
        sel = [q for q in R if q["kind"] == kind and q["grid"] == grid and q["h"] == h]
        out.append(max(abs(q[qty + ("_120" if raw else "")] / q[qty + "_" + ref] - 1) for q in sel))
    return np.array(out)


fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
for j, (kind, title) in enumerate((("wall", "no-slip wall"), ("free", "free surface"))):
    for i, (qty, ql) in enumerate((("Uz", r"$u_z$"), ("dthdt", r"$\dot\theta$"))):
        a = ax[i, j]
        a.semilogy(hs, err(kind, "sigma/2", qty, "point"), "x-", c="0.55", ms=4, lw=0.7, label=r"point, $h=\sigma/2$")
        a.semilogy(hs, err(kind, "sigma", qty, "reg"), "o-", c=COLORS[1], ms=4, mfc="none", lw=0.8, label=r"$h=\sigma$")
        a.semilogy(hs, err(kind, "sigma/2", qty, "reg"), "s-", c=COLORS[0], ms=4, mfc="none", lw=0.8, label=r"$h=\sigma/2$")
        a.semilogy(hs, err(kind, "sigma/2", qty, "reg", raw=True), "^:", c=COLORS[3], ms=4, mfc="none", lw=0.8,
                   label=r"$h=\sigma/2$, $L_x=120a$")
        a.set_ylim(1e-4, 1)
        if j == 0:
            a.set_ylabel(r"error in " + ql)
        if i == 1:
            a.set_xlabel(r"$d/a$" if TEX else "d/a")
h_, l_ = ax[0, 0].get_legend_handles_labels()
for a, lab in zip(ax.ravel(), "abcd"):
    a.text(-0.16, 1.04, r"(\textit{%s})" % lab if TEX else "(%s)" % lab, transform=a.transAxes)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=6.8, frameon=False)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "fig_convergence." + ext), dpi=200, bbox_inches="tight")

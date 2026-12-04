"""Figure of the accumulation test (doc/fig_accumulation.pdf, .png): sketch and results, from tests/work/accumulation/validate_accumulation.json
written by tests/validate_accumulation.py.  Run from fcm_c99/:  python3 doc/make_accumulation_figure.py"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from fcm_post import TEX, plt                       # noqa: E402
from fcm_theory import profile_GH                   # noqa: E402
import matplotlib as mpl                            # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import sketches                                     # noqa: E402

R = json.load(open(os.path.join(HERE, "..", "tests", "work", "accumulation", "validate_accumulation.json")))
z = np.array(R["z"]); zz = np.linspace(R["z0"], R["z1"], 300); H = R["H"]
cm = mpl.colormaps["viridis"]
fig = plt.figure(figsize=(7.0, 4.6))
gs = fig.add_gridspec(2, 3, height_ratios=(0.6, 1), width_ratios=(1, 1.15, 1))
sk = fig.add_subplot(gs[0, :]); sketches.accumulation(sk)
ax = [fig.add_subplot(gs[1, k]) for k in range(3)]

# (a) rise of the cells without hydrodynamic interactions, against the continuum model in time
times = ("0", "100", "200", "400", "800")
for k, tt in enumerate(times):
    c = cm(k / (len(times) - 0.6))
    ax[0].plot(R["nohydro"]["n_t"][tt], z, "o", c=c, ms=2.6, mfc="none", mew=0.7)
    ax[0].plot(R["nohydro"]["n_t_continuum"][tt], z, "-", c=c, lw=1.0, label=r"$%s$" % tt)
ax[0].set_xlabel(r"$n/\bar n$"); ax[0].set_ylabel(r"$z/a$"); ax[0].set_xlim(0, 6.5)
ax[0].legend(fontsize=6.5, loc="lower right", title=r"$tU_0/a$", title_fontsize=6.5, frameon=False)

# (b) mean height in time
for key, sty, c, lab in (("nohydro", "-", "0.65", r"$\phi=0.02$"),
                         ("dilute", "-", "0.3", r"$\phi=0.005$"),
                         ("hydro", "-", cm(0.55), r"$\phi=0.02$, interacting")):
    ax[1].plot(R[key]["t"], R[key]["zbar"], sty, c=c, lw=0.6, label=lab)
ax[1].plot(R["continuum"]["t"], R["continuum"]["zbar"], "k-", lw=1.2, label=r"continuum")
ax[1].set_xlim(0, 2000); ax[1].set_ylim(25, 55)
ax[1].set_xlabel(r"$tU_0/a$"); ax[1].set_ylabel(r"$\langle z\rangle/a$")
ax[1].legend(fontsize=6.3, loc="lower right", frameon=False)

# (c) equilibrium profiles against eq. (GH) of the guide (Ghorai & Hill 1999, their eq. 21)
for key, mk, c, lab in (("nohydro", "o", "0.6", r"$\phi=0.02$"), ("dilute", "^", "0.1", r"$\phi=0.005$"),
                        ("hydro", "s", cm(0.55), r"$\phi=0.02$, interacting")):
    ax[2].semilogx(R[key]["n_eq"], z, mk, c=c, ms=2.8, mfc="none", mew=0.7, label=lab)
ax[2].semilogx(R["dilute"]["amp_GH"] * profile_GH(zz, R["z0"], R["z1"], R["l_GH"]), zz, "k--", lw=1.0,
               label=r"$\ell=D/W_c$" if TEX else "D/Wc")
ax[2].semilogx(R["dilute"]["amp_exact"] * profile_GH(zz, R["z0"], R["z1"], R["l_exact"]), zz, "k-", lw=1.0,
               label=r"exact $\ell$" if TEX else "exact l")
for zb in (10, H - 10):
    ax[2].axhline(zb, c="0.7", lw=0.5, ls=":")
ax[2].set_xlabel(r"$n/\bar n$"); ax[2].set_xlim(8e-3, 12); ax[2].set_xticks([1e-2, 1e-1, 1, 10]); ax[2].legend(fontsize=6.0, loc="upper left", frameon=False)
for a in (ax[0], ax[2]):
    a.set_ylim(0, H)
fig.tight_layout(w_pad=0.8, h_pad=0.6)
sketches.label_row(fig, [sk], "a")
sketches.label_row(fig, ax, "bcd")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "fig_accumulation." + ext), dpi=200, bbox_inches="tight")

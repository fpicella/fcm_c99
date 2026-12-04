"""Near-contact figure of the user's guide (doc/fig_contact.pdf, .png): sketch, and a sphere pulled normal to a
no-slip wall down to a gap of 0.02a, for three widths of the Gaussian envelope, against Brenner (1961).
Reads tests/work/validate/validate_contact.json, written by tests/validate_contact.py.
Run from fcm_c99/: python3 doc/make_contact_figure.py   (NO_TEX=1 to render without LaTeX)"""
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
R = json.load(open(os.path.join(HERE, "..", "tests", "work", "validate", "validate_contact.json")))["rows"]
TEX = not os.environ.get("NO_TEX")


def brenner(d):
    al = np.arccosh(d); s = 0.0
    for n in range(1, 2000):
        if (2 * n + 1) * al > 600:
            break
        num = 2 * np.sinh((2 * n + 1) * al) + (2 * n + 1) * np.sinh(2 * al)
        den = 4 * np.sinh((n + .5) * al) ** 2 - (2 * n + 1) ** 2 * np.sinh(al) ** 2
        s += n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (num / den - 1)
    return 4 / 3 * np.sinh(al) * s


sig = sorted({round(q["sigma"], 6) for q in R})
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=(0.8, 1, 1)))
sketches.contact(axs[0])
ax = axs[1:]
gc = np.logspace(np.log10(0.015), 1, 200)
ax[0].loglog(gc, [1 / brenner(1 + g) for g in gc], "-", c="k", lw=1.0, label="Brenner (1961)")
ax[1].axhline(1, c="k", lw=1.0)
cases = [(s, False) for s in sig]                  # the grid h = sigma/2 (in the data) is quoted in the text
for s, fine in cases:
    sel = [q for q in R if round(q["sigma"], 6) == s and (q["h"] < 0.75 * s) == fine]
    k = sig.index(s)
    col = (COLORS[3], COLORS[0], COLORS[1])[k]
    mk = "x" if fine else "osd"[k]
    lab = (r"$\sigma=%.2fa$" % s) + (r", $h=\sigma/2$" if fine else "")
    g = np.array([q["d"] - 1 for q in sel])
    kw = dict(c=col, ms=4.5 if fine else 4, mfc="none", mew=0.8, lw=0)
    ax[0].loglog(g, [q["fcm"] for q in sel], mk, label=lab, **kw)
    ax[1].loglog(g, [q["fcm"] / q["exact"] for q in sel], mk, **kw)
ax[0].set_xlabel(r"$(d-a)/a$"); ax[0].set_ylabel(r"$6\pi\mu aU/F$")
ax[1].set_xlabel(r"$(d-a)/a$"); ax[1].set_ylabel(r"$U/U_{\mathrm{exact}}$" if TEX else "U/U_exact")
ax[1].set_ylim(0.1, 50)
h_, l_ = ax[0].get_legend_handles_labels()
fig.tight_layout(w_pad=0.8, rect=(0, 0.1, 1, 1))
sketches.label_row(fig, axs, "abc")
fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=7, frameon=False, handletextpad=0.3, columnspacing=1.2)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "fig_contact." + ext), dpi=200, bbox_inches="tight", pad_inches=0.02)
for s, fine in cases + [(sig[1], True)]:
    sel = [q for q in R if round(q["sigma"], 6) == s and (q["h"] < 0.75 * s) == fine]
    print("sigma = %.3f%s: " % (s, " h/2" if fine else "") + ", ".join("%g:%.3f" % (q["d"], q["fcm"] / q["exact"]) for q in sel))

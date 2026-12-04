"""Flow-field figure of the user's guide (doc/fig_flow.pdf, .png), made with the functions of tools/plot_flow.py
(one solver call per panel, grid h = sigma/2). Run from fcm_c99/:  python3 doc/make_flow_figure.py  (about 1 minute)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from plot_flow import case_free, case_boundary, plt, TEX   # noqa: E402

fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
case_free(1.0, ax=ax[0], labels=False); case_free(-1.0, ax=ax[1], labels=False)
im = case_boundary(1.0, 4.0, 30.0, False, ax=ax[2])
ax[2].set_ylim(0, 12); ax[2].set_xlim(-7.5, 7.5)
for a in ax:
    a.tick_params(labelsize=7)
for a, lab in zip(ax, "abc"):
    a.text(-0.2, 1.06, r"(\textit{%s})" % lab if TEX else "(%s)" % lab, transform=a.transAxes)
fig.tight_layout(w_pad=0.6)
cb = fig.colorbar(im, ax=list(ax), fraction=0.015, pad=0.015); cb.set_label(r"$|\bm u|/U_0$" if TEX else "|u|/U0")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "fig_flow." + ext), dpi=200, bbox_inches="tight")

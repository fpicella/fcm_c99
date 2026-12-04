"""Sketch of the force-coupling method for the user's guide (doc/fig_fcm_sketch.pdf, .png).
The flow is computed, not drawn: one Gaussian force monopole is spread on a periodic grid, the Stokes
equations are solved by FFT as in eq. (fourier) of the guide, and the flow is averaged over the envelope of a
second cell. Run from fcm_c99/: python3 doc/make_fcm_sketch.py   (NO_TEX=1 to render without LaTeX)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")
import plotstyle  # noqa: F401
plotstyle.mpl.rcParams["text.latex.preamble"] += r"\usepackage{bm}"
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from plotstyle import COLORS

HERE = os.path.dirname(os.path.abspath(__file__))
a = 1.0; sig = a / np.sqrt(np.pi); h = sig; P = int(np.ceil(3.5 * sig / h))

# ---- Stokes flow of one Gaussian force F = e_x on a periodic grid (mu = 1), box 24a
L = 24.0; n = 96; dx = L / n
x = (np.arange(n) - n // 2) * dx
X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
X1 = np.array([-2.5, 0.0, 0.0]); X2 = np.array([2.5, 1.6, 0.0])
D = (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-((X - X1[0]) ** 2 + (Y - X1[1]) ** 2 + Z ** 2) / (2 * sig ** 2))
k = 2 * np.pi * np.fft.fftfreq(n, dx)
KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij"); K2 = KX ** 2 + KY ** 2 + KZ ** 2; K2[0, 0, 0] = 1
fh = np.fft.fftn(D)
u = [np.real(np.fft.ifftn((float(i == 0) - Ki * KX / K2) * fh / K2)) for i, Ki in enumerate((KX, KY, KZ))]
for c in u:
    c -= c.mean()
ux, uy = u[0][:, :, n // 2], u[1][:, :, n // 2]
D2 = (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-((X - X2[0]) ** 2 + (Y - X2[1]) ** 2 + Z ** 2) / (2 * sig ** 2))
U2 = np.array([np.sum(c * D2) * dx ** 3 for c in u])

x2 = x[:, None] * np.ones(n)[None, :]; y2 = x2.T
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.9))
W = 5.2
# (a) spreading
for v in np.arange(-W, W + 1e-9, h):
    ax[0].axvline(v + X1[0] % h, c="0.85", lw=0.4); ax[0].axhline(v, c="0.85", lw=0.4)
ax[0].contourf(x2, y2, D[:, :, n // 2], levels=np.linspace(0.02, 1, 12) * D.max(), cmap="Greys", alpha=0.9)
ax[0].add_patch(Circle(X1[:2], a, fill=False, ls="--", lw=0.8, ec="k"))
ax[0].add_patch(Rectangle(X1[:2] - (P + 0.5) * h, (2 * P + 1) * h, (2 * P + 1) * h, fill=False, lw=0.8, ec=COLORS[0]))
ax[0].annotate("", xy=X1[:2] + [1.9, 0], xytext=X1[:2], arrowprops=dict(arrowstyle="-|>", lw=1.2, color=COLORS[3]))
ax[0].text(X1[0] + 2.0, X1[1] + 0.25, r"$\bm F$" if plotstyle.mpl.rcParams["text.usetex"] else "F", fontsize=9)
ax[0].plot([X1[0], X1[0] - a / np.sqrt(2)], [X1[1], X1[1] + a / np.sqrt(2)], "k-", lw=0.7)
ax[0].text(X1[0] - 0.62, X1[1] + 0.22, r"$a$", fontsize=8)

ax[0].text(X1[0] - (P + 0.5) * h, X1[1] + (P + 0.5) * h + 0.2, r"$(2P+1)h$", fontsize=7, color=COLORS[0])
ax[0].set_xlim(X1[0] - W / 2 - 0.4, X1[0] + W / 2 + 0.4); ax[0].set_ylim(-W / 2 - 0.4, W / 2 + 0.4)
# (b) Stokes solve on the grid
sp = np.hypot(ux, uy)
ax[1].pcolormesh(x2, y2, sp, cmap="viridis", shading="auto", vmin=0, vmax=np.percentile(sp, 99.5))
ax[1].streamplot(x, x, ux.T, uy.T, color="w", linewidth=0.5, density=0.9, arrowsize=0.6)
ax[1].add_patch(Circle(X1[:2], a, fill=False, ls="--", lw=0.8, ec="w"))
ax[1].add_patch(Circle(X2[:2], a, fill=False, ls="--", lw=0.8, ec="w"))
ax[1].set_xlim(-6.5, 6.5); ax[1].set_ylim(-6.5, 6.5)
# (c) averaging over the envelope of the second cell
ax[2].quiver(x2[::2, ::2], y2[::2, ::2], ux[::2, ::2], uy[::2, ::2], color="0.55", scale=0.25, width=0.006)
ax[2].contour(x2, y2, D2[:, :, n // 2], levels=np.array([0.1, 0.4, 0.8]) * D2.max(), colors=[COLORS[0]], linewidths=0.7)
ax[2].add_patch(Circle(X2[:2], a, fill=False, ls="--", lw=0.8, ec="k"))
ax[2].annotate("", xy=X2[:2] + 1.9 * U2[:2] / np.hypot(*U2[:2]), xytext=X2[:2], arrowprops=dict(arrowstyle="-|>", lw=1.4, color=COLORS[3]))
tip = X2[:2] + 1.9 * U2[:2] / np.hypot(*U2[:2])
ax[2].text(tip[0] - 0.1, tip[1] + 0.3, r"$\tilde{\bm U}$" if plotstyle.mpl.rcParams["text.usetex"] else "U", fontsize=9)
ax[2].set_xlim(X2[0] - W / 2 - 0.4, X2[0] + W / 2 + 0.4); ax[2].set_ylim(X2[1] - W / 2 - 0.4, X2[1] + W / 2 + 0.4)
for q in ax:
    q.set_aspect("equal"); q.set_xlabel(r"$x/a$")
    q.xaxis.set_major_locator(plt.MultipleLocator(2)); q.yaxis.set_major_locator(plt.MultipleLocator(2))
    q.tick_params(labelsize=7)
for q in ax:
    q.set_ylabel(r"$y/a$", labelpad=1)
# cell centres X_1 (forced) and X_2 (probe), plane z = 0
for q in ax:
    for P_, lab_ in ((X1, r"$\bm X_1$"), (X2, r"$\bm X_2$")):
        xl, yl = q.get_xlim(), q.get_ylim()
        if xl[0] < P_[0] < xl[1] and yl[0] < P_[1] < yl[1]:
            q.plot(P_[0], P_[1], "+", c="w" if q is ax[1] else "k", ms=5, mew=0.8, zorder=5)
            q.text(P_[0] + 0.95, P_[1] - 1.25, lab_, fontsize=7, color="w" if q is ax[1] else "k", zorder=5, ha="left")
for q, lab in zip(ax, "abc"):
    q.text(-0.2, 1.04, r"(\textit{%s})" % lab if plotstyle.mpl.rcParams["text.usetex"] else "(%s)" % lab, transform=q.transAxes, fontsize=9)
fig.tight_layout(w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "fig_fcm_sketch." + ext), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("U2 =", U2, " Stokes velocity of cell 1 =", 1 / (6 * np.pi))

"""Figure of the vertical-plane bioconvection example (doc/fig_bioconvection.pdf, .png).
Run first:  ./build_serial/fcm_slab examples/bioconvection_xz.in      (writes runs/bioconvection_xz)
Then, from fcm_c99/:  python3 doc/make_bioconvection_figure.py [run folder]   (NO_TEX=1 without LaTeX)
Uses the functions of tools/fcm_post.py."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from fcm_post import load_run, smooth_x, TEX, plt   # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "runs", "bioconvection_xz")
R = load_run(RUN); S, t, Lx, H = R["snaps"], R["t"], R["Lx"], R["H"]
nf = len(S); i0 = nf * 3 // 8                     # averages from t = 3T/8 (after the onset)


def plume_x(q):
    """Position of the plume: circular mean of x over the cells of the bulk."""
    m = (q[:, 2] > 10) & (q[:, 2] < H - 10)
    return (np.angle(np.mean(np.exp(2j * np.pi * q[m, 0] / Lx))) % (2 * np.pi)) * Lx / (2 * np.pi)


xp = np.array([plume_x(q) for q in S])
xs = np.unwrap(xp * 2 * np.pi / Lx) * Lx / (2 * np.pi)
xs = np.convolve(np.pad(xs, 4, mode="edge"), np.ones(9) / 9, mode="valid")   # smoothed track

fig = plt.figure(figsize=(7.0, 5.4))
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
# (a) cells at the last snapshot, coloured by e_z, recentred on the plume
q = S[-1]; xc = (q[:, 0] - xs[-1] + Lx / 2) % Lx
sc = ax[0].scatter(xc, q[:, 2], s=4, c=q[:, 5], cmap="viridis", vmin=-1, vmax=1, lw=0)
# (b) concentration averaged in the frame of the plume
nb, nz = int(Lx / 2.5), int(H / 2.5)
C = sum(np.histogram2d(S[i][:, 2], (S[i][:, 0] - xs[i] + Lx / 2) % Lx, bins=(nz, nb), range=((0, H), (0, Lx)))[0]
        for i in range(i0, nf)) / (nf - i0)
C = smooth_x(C, 1.0); C /= C.mean()
zc = (np.arange(nz) + 0.5) * H / nz; bulk = (zc > 10) & (zc < H - 10)
im = ax[1].imshow(C, origin="lower", extent=(0, Lx, 0, H), cmap="viridis", vmin=0, vmax=np.percentile(C[bulk], 99),
                  interpolation="bicubic")
fig.colorbar(im, cax=ax[1].inset_axes([1.03, 0, 0.04, 1]), extend="max")
for a in ax[:2]:
    a.set_xlim(0, Lx); a.set_ylim(0, H); a.set_aspect("equal"); a.set_xlabel(r"$x/a$")
    a.set_ylabel(r"$z/a$")
# (c) column density of the bulk against time (lab frame), with the plume track
nb2 = int(Lx / 2)
K = np.array([np.histogram(q[(q[:, 2] > 10) & (q[:, 2] < H - 10), 0] % Lx, bins=nb2, range=(0, Lx))[0] for q in S], float)
K = smooth_x(K, 1.5); K = np.array([np.convolve(np.pad(K[:, j], 2, mode="wrap"), np.ones(5) / 5, mode="valid") for j in range(nb2)]).T
K /= K.mean()
ax[2].imshow(K, origin="lower", aspect="auto", extent=(0, Lx, 0, t[-1]), cmap="gray_r", vmin=0, vmax=np.percentile(K, 99))
ax[2].plot(xs % Lx, t, ".", c="C0", ms=1.5)
ax[2].set_xlabel(r"$x/a$"); ax[2].set_ylabel(r"$tU_0/a$"); ax[2].set_xlim(0, Lx)
# (d) horizontally averaged profile and profile through the plume
n_all = C.mean(axis=1); jc = slice(int(nb * 0.4), int(nb * 0.6))
ax[3].plot(n_all, zc, "k-", label=r"horizontal mean")
ax[3].plot(C[:, jc].mean(axis=1), zc, "-", c="C0", label=r"plume, $|x-x_p|<0.1L_x$")
ax[3].set_xlabel(r"$n/\bar n$"); ax[3].set_ylabel(r"$z/a$"); ax[3].set_ylim(0, H)
for a, lab in zip(ax, "abcd"):
    a.text(-0.2, 1.06, r"(\textit{%s})" % lab if TEX else "(%s)" % lab, transform=a.transAxes)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "fig_bioconvection." + ext), dpi=200, bbox_inches="tight")
print("plume drift over the run: %.1f a" % (xs[-1] - xs[0]))

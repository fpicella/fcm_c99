"""Flow field around squirmers computed by fcm_slab (mode = velocities, dump_grid = 1), drawn in a plane.

  python3 tools/plot_flow.py free  [--beta B]            one squirmer in a periodic cube; left half fcm_slab,
                                                         right half the exact flow of Blake (1971), lab frame
  python3 tools/plot_flow.py wall  [--beta B] [--h H] [--tilt DEG]
                                                         one squirmer at height H above the no-slip bottom of a slab
  python3 tools/plot_flow.py surface [--beta B] [--h H] [--tilt DEG]
                                                         one squirmer at depth H below the free surface
  python3 tools/plot_flow.py config FILE.npz --L Lx Ly Lz [--slab] [--y Y]
                                                         any configuration (arrays X, F, T, S, q as for mode = velocities)

The plane shown is y = Y (default: the y of the first cell). Colour, |u|/U0 on a logarithmic scale (viridis);
lines, streamlines in the plane. Units: a = 1, mu = 1, B1 = 3/2 (U0 = 1); beta = B2/B1 (> 0: puller).
Output: PDF and PNG in the current folder (--out NAME). Set NO_TEX=1 without a LaTeX installation.
As a module: solve_grid(...) returns the grid velocity and its coordinates; blake_flow(...) the exact flow.
"""
import os, sys, argparse, subprocess, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")
import plotstyle  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("FCM_BIN", os.path.join(HERE, "..", "build_serial", "fcm_slab"))
SIG = 1 / np.sqrt(np.pi); B1 = 1.5
TEX = not os.environ.get("NO_TEX")
if TEX:
    plotstyle.mpl.rcParams["text.latex.preamble"] += r"\usepackage{bm}"


def moments(e, beta):
    e = np.asarray(e, float); e = e / np.linalg.norm(e)
    return 4 * np.pi * beta * B1 * (np.outer(e, e) - np.eye(3) / 3), B1 / 3 * e


def solve_grid(X, F, T, S, q, L, slab=False, h=SIG / 2, threads=4, keys=None):
    """Run fcm_slab once; return (U, W, u, x, y, z): cell velocities, rotation rates, grid velocity u[3, nx, ny, nz]
    and the grid coordinates. With slab=True: no-slip bottom z = 0, free surface z = Lz/2 (half domain)."""
    n = len(X)
    with tempfile.TemporaryDirectory() as d:
        cfg, out, inp = (os.path.join(d, f) for f in ("cfg.npz", "out.npz", "run.in"))
        np.savez(cfg, X=np.asarray(X, float), F=np.asarray(F, float).reshape(n, 3), T=np.asarray(T, float).reshape(n, 3),
                 S=np.asarray(S, float).reshape(n, 3, 3), q=np.asarray(q, float).reshape(n, 3))
        k = dict(mode="velocities", Lx=L[0], Ly=L[1], Lz=L[2], config=cfg, output=out, threads=threads, dump_grid=1, h=h)
        if slab:
            k.update(zsym=1, fft_grid=1, k0fix=1, noslip=1)
        k.update(keys or {})
        open(inp, "w").write("".join("%s = %s\n" % kv for kv in k.items()))
        subprocess.run([BIN, inp], check=True, stdout=subprocess.DEVNULL)
        o = np.load(out); u = np.array(o["u"]); hg = float(o["h"])
        U, W = np.array(o["U"]), np.array(o["W"])
    x, y, z = (np.arange(m) * hg for m in u.shape[1:])
    return U, W, u, x, y, z


def blake_flow(xr, zr, beta):
    """Blake (1971): flow (u_x, u_z) around a spherical squirmer at the origin swimming along +z, lab frame."""
    r = np.hypot(xr, zr); th = np.arctan2(np.abs(xr), zr); B2 = beta * B1
    P2 = (3 * np.cos(th) ** 2 - 1) / 2
    ur = 2 / 3 * B1 / r ** 3 * np.cos(th) + B2 * (1 / r ** 4 - 1 / r ** 2) * P2
    ut = B1 / (3 * r ** 3) * np.sin(th) + B2 / r ** 4 * np.sin(th) * np.cos(th)
    s = np.sign(xr)
    return s * (ur * np.sin(th) + ut * np.cos(th)), ur * np.cos(th) - ut * np.sin(th)


def plane(u, x, y, z, Y):
    j = int(np.argmin(abs(y - Y)))
    return u[0][:, j, :].T, u[2][:, j, :].T       # (nz, nx)


def draw(ax, xg, zg, ux, uz, cells, vmin=1e-3, vmax=1.0, density=1.3):
    sp = np.hypot(ux, uz)
    im = ax.pcolormesh(xg, zg, np.clip(sp, vmin, None), cmap="viridis", norm=LogNorm(vmin, vmax), shading="auto",
                       rasterized=True)
    ax.streamplot(xg, zg, ux, uz, color="w", linewidth=0.5, density=density, arrowsize=0.6)
    for (cx, cz), (ex, ez) in cells:
        ax.add_patch(Circle((cx, cz), 1.0, fc="0.85", ec="k", lw=0.6, zorder=4))
        ax.annotate("", xy=(cx + 0.8 * ex, cz + 0.8 * ez), xytext=(cx - 0.8 * ex, cz - 0.8 * ez),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="k"), zorder=5)
    ax.set_aspect("equal"); ax.set_xlabel(r"$x/a$" if TEX else "x/a"); ax.set_ylabel(r"$z/a$" if TEX else "z/a")
    return im


def case_free(beta, W=8.0, ax=None, labels=True):
    L = 48.0
    e = [0, 0, 1]; S, q = moments(e, beta)
    _, _, u, x, y, z = solve_grid([[L / 2] * 3], [0, 0, 0], [0, 0, 0], S, q, (L, L, L))
    i0, k0 = int(round(L / 2 / (x[1] - x[0]))), int(round(L / 2 / (z[1] - z[0])))
    X, Z = x - x[i0], z - z[k0]; ux, uz = plane(u, x, y, z, y[int(round(L / 2 / (y[1] - y[0])))])
    sx, sz = abs(X) <= W, abs(Z) <= W
    X, Z, ux, uz = X[sx], Z[sz], ux[np.ix_(sz, sx)], uz[np.ix_(sz, sx)]
    XX, ZZ = np.meshgrid(X, Z)
    bx, bz = blake_flow(XX, ZZ, beta)
    right = XX > 0
    ux = np.where(right, bx, ux); uz = np.where(right, bz, uz)
    inside = np.hypot(XX, ZZ) < 1
    ux[inside] = np.nan; uz[inside] = np.nan
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
    im = draw(ax, X, Z, np.nan_to_num(ux), np.nan_to_num(uz), [((0, 0), (0, 1))])
    ax.axvline(0, c="w", lw=0.6, ls="--")
    if labels:   # which half is which (the guide's figure says it in the caption instead)
        ax.text(-W + 0.4, W - 1.2, r"\texttt{fcm\_c99}" if TEX else "fcm_c99", color="w", fontsize=7, bbox=dict(fc="k", ec="none", alpha=0.55, pad=1.5))
        ax.text(W - 0.4, W - 1.2, r"Blake (1971)" if TEX else "Blake 1971", color="w", fontsize=7, ha="right", bbox=dict(fc="k", ec="none", alpha=0.55, pad=1.5))
    ax.set_xlim(-W, W); ax.set_ylim(-W, W)
    if fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=r"$|\bm u|/U_0$" if TEX else "|u|/U0")
    return fig if fig is not None else im


def case_boundary(beta, hh, tilt, surface, ax=None):
    L, Lz = 64.0, 80.0                         # slab 0 < z < 40: no-slip bottom, free surface on top
    H = Lz / 2; zc = H - hh if surface else hh
    t = np.radians(tilt); e = [np.cos(t), 0, np.sin(t)]
    S, q = moments(e, beta)
    _, _, u, x, y, z = solve_grid([[L / 2, L / 2, zc]], [0, 0, 0], [0, 0, 0], S, q, (L, L, Lz), slab=True)
    ux, uz = plane(u, x, y, z, L / 2)
    W = 10.0; sx = abs(x - L / 2) <= W
    sz = (z >= H - 2 * W) if surface else (z <= 2 * W)
    X, Z = x[sx] - L / 2, z[sz]
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.8, 2.4))
    im = draw(ax, X, Z, ux[np.ix_(sz, sx)], uz[np.ix_(sz, sx)], [((0, zc), (e[0], e[2]))])
    if surface:
        ax.axhline(H, c="k", lw=1.5); ax.set_ylim(H - 2 * W, H)
    else:
        ax.axhline(0, c="k", lw=2.0); ax.set_ylim(0, 2 * W)
    ax.set_xlim(-W, W)
    if fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03, label=r"$|\bm u|/U_0$" if TEX else "|u|/U0")
    return fig if fig is not None else im


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=("free", "wall", "surface", "config"))
    ap.add_argument("file", nargs="?")
    ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--h", type=float, default=4.0)
    ap.add_argument("--tilt", type=float, default=30.0)
    ap.add_argument("--L", type=float, nargs=3); ap.add_argument("--slab", action="store_true"); ap.add_argument("--y", type=float)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.case == "free":
        fig = case_free(a.beta)
    elif a.case in ("wall", "surface"):
        fig = case_boundary(a.beta, a.h, a.tilt, a.case == "surface")
    else:
        c = np.load(a.file)
        _, _, u, x, y, z = solve_grid(c["X"], c["F"], c["T"], c["S"], c["q"], a.L, slab=a.slab)
        ux, uz = plane(u, x, y, z, c["X"][0][1] if a.y is None else a.y)
        fig, ax = plt.subplots(figsize=(5, 5 * z[-1] / x[-1] + 0.5))
        e = c["q"] / np.maximum(np.linalg.norm(c["q"], axis=1)[:, None], 1e-30)
        im = draw(ax, x, z, ux, uz, [((p[0], p[2]), (d[0], d[2])) for p, d in zip(c["X"], e)])
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    name = a.out or "flow_%s_beta%g" % (a.case, a.beta)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(name + "." + ext, dpi=200)
    print("wrote", name + ".pdf")

"""Post-processing of fcm_slab runs (run.npz and params.json in the run folder).

  python3 tools/fcm_post.py snapshot      RUN [--t T]                  cells at time T (default: last)
  python3 tools/fcm_post.py concentration RUN [--t0 T0] [--t1 T1]      time-averaged n/n_mean in the (x, z) plane
  python3 tools/fcm_post.py profile       RUN [--t0 T0] [--t1 T1]      horizontally averaged n(z)/n_mean and <e_z>(z)
  python3 tools/fcm_post.py frames        RUN [--every K]              one PNG per snapshot (for a movie, see below)
  python3 tools/fcm_post.py sequence      RUN [--times T1 T2 ...]      snapshots at several times on one figure

Each command writes a PDF and a PNG in RUN/post/ (option --out to change). Times are in units of a/U0.
In the (x, z) maps the top and bottom layers, where gyrotactic cells accumulate, are much denser than the bulk;
the colour range is set by the bulk (--bulk, default 10a away from both planes) and the layers saturate.
A movie from the frames:  ffmpeg -framerate 12 -i RUN/post/frames/f%04d.png -pix_fmt yuv420p movie.mp4
Set NO_TEX=1 to render without a LaTeX installation. Also usable as a module: load_run, concentration_xz.
"""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")
import plotstyle  # noqa: F401
import matplotlib.pyplot as plt

TEX = not os.environ.get("NO_TEX")


def load_run(run):
    """Return a dict with snaps (nsnap, N, 6: x, y, z, ex, ey, ez), times, Lx, Ly, H and the parameters."""
    r = np.load(os.path.join(run, "run.npz")); p = json.load(open(os.path.join(run, "params.json")))
    S = r["snaps"].astype(float)
    dt_snap = p["dt"] * p["every"]
    return dict(snaps=S, t=p.get("t0", 0) + np.arange(len(S)) * dt_snap, Lx=float(r["Lx"]), Ly=float(r["Ly"]),
                H=float(r["H"]), p=p)


def smooth_x(a, s):
    """Gaussian smoothing along the last axis (periodic), width s in bins."""
    k = np.fft.rfftfreq(a.shape[-1]) * 2 * np.pi
    return np.fft.irfft(np.fft.rfft(a, axis=-1) * np.exp(-0.5 * (k * s) ** 2), n=a.shape[-1], axis=-1)


def concentration_xz(R, i0, i1, dx=3.0, sx=1.0):
    """Time-averaged number density n/n_mean on bins of size dx (in a), snapshots i0 <= i < i1."""
    nb, nz = max(1, int(R["Lx"] / dx)), max(1, int(R["H"] / dx))
    C = sum(np.histogram2d(q[:, 2], q[:, 0] % R["Lx"], bins=(nz, nb), range=((0, R["H"]), (0, R["Lx"])))[0]
            for q in R["snaps"][i0:i1]) / max(1, i1 - i0)
    C = smooth_x(C, sx) if sx > 0 else C
    return C / C.mean()


def window(R, t0, t1):
    t = R["t"]
    t0 = t[len(t) // 2] if t0 is None else t0
    t1 = t[-1] if t1 is None else t1
    i0 = int(np.searchsorted(t, t0)); i1 = int(np.searchsorted(t, t1, side="right"))
    return i0, max(i1, i0 + 1)


def lab(s):
    return s if TEX else s.replace("$", "").replace("\\", "")


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, name + "." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote", os.path.join(out, name + ".pdf"))


def cmd_snapshot(R, a):
    i = len(R["t"]) - 1 if a.t is None else int(np.argmin(abs(R["t"] - a.t)))
    s = R["snaps"][i]; Lx, H = R["Lx"], R["H"]
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * H / Lx + 0.8))
    ax.quiver(s[:, 0] % Lx, s[:, 2], s[:, 3], s[:, 5], s[:, 5], cmap="viridis", clim=(-1, 1), scale=60, width=0.0025,
              headwidth=3, pivot="mid")
    ax.set_xlim(0, Lx); ax.set_ylim(0, H); ax.set_aspect("equal")
    ax.set_xlabel(lab(r"$x/a$")); ax.set_ylabel(lab(r"$z/a$")); ax.set_title(lab(r"$t=%.0f\,a/U_0$, colour $e_z$" % R["t"][i]))
    fig.tight_layout(); save(fig, a.out, "snapshot_t%04.0f" % R["t"][i])


def cmd_concentration(R, a):
    i0, i1 = window(R, a.t0, a.t1)
    C = concentration_xz(R, i0, i1, dx=a.dx)
    nz = C.shape[0]; z = (np.arange(nz) + 0.5) * R["H"] / nz
    bulk = (z > a.bulk) & (z < R["H"] - a.bulk)
    vmax = np.percentile(C[bulk], 99) if bulk.any() else C.max()
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * R["H"] / R["Lx"] + 0.9))
    im = ax.imshow(C, origin="lower", extent=(0, R["Lx"], 0, R["H"]), cmap="viridis", vmin=0, vmax=vmax,
                   interpolation="bicubic")
    ax.set_xlabel(lab(r"$x/a$")); ax.set_ylabel(lab(r"$z/a$"))
    ax.set_title(lab(r"$n/\bar n$, $%.0f\le tU_0/a\le%.0f$ (colour range set by the bulk)" % (R["t"][i0], R["t"][i1 - 1])))
    fig.colorbar(im, ax=ax, extend="max", fraction=0.03, pad=0.02)
    fig.tight_layout(); save(fig, a.out, "concentration")


def cmd_profile(R, a):
    i0, i1 = window(R, a.t0, a.t1)
    nz = max(1, int(R["H"] / a.dx)); ed = np.linspace(0, R["H"], nz + 1); zc = 0.5 * (ed[1:] + ed[:-1])
    n = np.zeros(nz); ez = np.zeros(nz)
    for q in R["snaps"][i0:i1]:
        k = np.clip(np.digitize(q[:, 2], ed) - 1, 0, nz - 1)
        n += np.bincount(k, minlength=nz); ez += np.bincount(k, weights=q[:, 5], minlength=nz)
    ez = np.where(n > 0, ez / np.maximum(n, 1), np.nan); n /= n.mean()
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 3.0), sharey=True)
    ax[0].plot(n, zc, "k-"); ax[0].set_xlabel(lab(r"$n/\bar n$")); ax[0].set_ylabel(lab(r"$z/a$"))
    ax[1].plot(ez, zc, "k-"); ax[1].set_xlabel(lab(r"$\langle e_z\rangle$")); ax[1].axvline(0, c="0.6", lw=0.5)
    fig.suptitle(lab(r"$%.0f\le tU_0/a\le%.0f$" % (R["t"][i0], R["t"][i1 - 1])), fontsize=9)
    fig.tight_layout(); save(fig, a.out, "profile")


def cmd_sequence(R, a):
    t = R["t"]; T = a.times or [t[0], t[len(t) // 40], t[len(t) // 20], t[len(t) // 10], t[len(t) // 5], t[-1]]
    idx = [int(np.argmin(abs(t - x))) for x in T]
    nc = 3 if len(idx) > 4 else len(idx); nr = int(np.ceil(len(idx) / nc))
    Lx, H = R["Lx"], R["H"]; w = 7.0 / nc
    fig, axs = plt.subplots(nr, nc, figsize=(7.0, nr * w * H / Lx + 0.35 * nr), squeeze=False)
    for k, ax in enumerate(axs.ravel()):
        if k >= len(idx):
            ax.axis("off"); continue
        s = R["snaps"][idx[k]]
        sc = ax.scatter(s[:, 0] % Lx, s[:, 2], s=2.5, c=s[:, 5], cmap="viridis", vmin=-1, vmax=1, lw=0)
        ax.set_xlim(0, Lx); ax.set_ylim(0, H); ax.set_aspect("equal")
        ax.set_title(lab(r"$t=%.0f\,a/U_0$" % t[idx[k]]), fontsize=8); ax.tick_params(labelsize=7)
        if k % nc == 0:
            ax.set_ylabel(lab(r"$z/a$"), fontsize=8)
        if k // nc == nr - 1:
            ax.set_xlabel(lab(r"$x/a$"), fontsize=8)
    fig.tight_layout()
    cb = fig.colorbar(sc, ax=axs.ravel().tolist(), fraction=0.02, pad=0.02); cb.set_label(lab(r"$e_z$"))
    save(fig, a.out, "sequence")


def cmd_frames(R, a):
    out = os.path.join(a.out, "frames"); os.makedirs(out, exist_ok=True)
    Lx, H = R["Lx"], R["H"]
    for j, i in enumerate(range(0, len(R["t"]), a.every)):
        s = R["snaps"][i]
        fig, ax = plt.subplots(figsize=(7.0, 7.0 * H / Lx + 0.6))
        ax.scatter(s[:, 0] % Lx, s[:, 2], s=3, c=s[:, 5], cmap="viridis", vmin=-1, vmax=1, lw=0)
        ax.set_xlim(0, Lx); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(lab(r"$t=%.0f\,a/U_0$" % R["t"][i]))
        fig.tight_layout(); fig.savefig(os.path.join(out, "f%04d.png" % j), dpi=150); plt.close(fig)
    print("wrote", j + 1, "frames in", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("snapshot", "concentration", "profile", "frames", "sequence"))
    ap.add_argument("run"); ap.add_argument("--out")
    ap.add_argument("--t", type=float); ap.add_argument("--t0", type=float); ap.add_argument("--t1", type=float)
    ap.add_argument("--dx", type=float, default=3.0, help="bin size in a (default 3)")
    ap.add_argument("--bulk", type=float, default=10.0, help="distance from the planes excluded from the colour range")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--times", type=float, nargs="+")
    a = ap.parse_args(); a.out = a.out or os.path.join(a.run, "post")
    R = load_run(a.run)
    dict(snapshot=cmd_snapshot, concentration=cmd_concentration, profile=cmd_profile, frames=cmd_frames, sequence=cmd_sequence)[a.command](R, a)

"""Sketches of the configurations of the validation tests, drawn next to their results by the figure scripts
of doc/ (geometry, boundaries, placement of the cells and forcing, as set in tests/validate_analytic.py,
tests/validate_contact.py, tests/validate_squirmer.py and examples/accumulation_xz.in). Not to scale.
Each function draws in the data coordinates of an axes box of 4 x 3.2 (squirmer_boundaries: 8 x 3.2; accumulation: 8.3 x 2.3)."""
import numpy as np
import plotstyle
from matplotlib.patches import Circle, Rectangle
from plotstyle import COLORS

plotstyle.mpl.rcParams["text.latex.preamble"] += r"\usepackage{bm}"
CF, CE, CS = COLORS[3], COLORS[0], COLORS[1]      # force arrows, swimming direction, free surface
fs = 7.5


def setup(ax, w=4.0, h=3.2):
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")


def arrow(ax, p, d, c=CF, lw=1.1, ms=8):
    ax.annotate("", xy=(p[0] + d[0], p[1] + d[1]), xytext=p,
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=c, mutation_scale=ms, shrinkA=0, shrinkB=0))


def sphere(ax, p, r=0.35, fc="0.75", lw=0.7):
    ax.add_patch(Circle(p, r, fc=fc, ec="k", lw=lw, zorder=3))


def wall(ax, y, x0, x1, top=False, step=0.25):
    """rigid wall: thick line with hatching on the solid side"""
    ax.plot([x0, x1], [y, y], "k-", lw=1.4)
    s = 1 if top else -1
    for x in np.arange(x0 + 0.1, x1, step):
        ax.plot([x, x - 0.18], [y, y + s * 0.18], "k-", lw=0.5)


def free(ax, y, x0, x1):
    """free surface: line with a small triangle"""
    ax.plot([x0, x1], [y, y], "-", c=CS, lw=1.4)
    ax.plot([x1 - 0.45], [y + 0.12], "v", c=CS, ms=4)


def dim(ax, p0, p1, txt, off=(0.08, 0), c="k"):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", lw=0.6, color=c, shrinkA=0, shrinkB=0))
    ax.text(0.5 * (p0[0] + p1[0]) + off[0], 0.5 * (p0[1] + p1[1]) + off[1], txt, fontsize=fs, color=c)


def hasimoto(q):
    """one sphere pulled by a force in a periodic cube of side L, with its periodic images"""
    setup(q)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            x0, y0 = 1.25 + 1.5 * i, 1.55 + 1.5 * j
            if 0 < x0 + 1.5 and x0 < 4 and 0 < y0 + 1.5 and y0 < 3.2:
                me = (i, j) == (0, 0)
                q.add_patch(Rectangle((x0 - 0.75, y0 - 0.75), 1.5, 1.5, fill=False, ls="-" if me else ":",
                                      ec="k" if me else "0.5", lw=0.7))
                sphere(q, (x0, y0), 0.2, fc="0.75" if me else "0.92")
                arrow(q, (x0, y0), (0, -0.45), c=CF if me else "0.6", lw=0.9)
    dim(q, (0.5, 0.62), (2.0, 0.62), r"$L$", off=(-0.06, -0.22))
    q.text(1.36, 1.2, r"$\bm F$", fontsize=fs)


def brenner(q):
    """sphere pulled towards the no-slip bottom (left) or towards the free surface (right) of a slab"""
    setup(q)
    wall(q, 0.5, 0.3, 3.7); free(q, 2.9, 0.3, 3.7)
    sphere(q, (1.1, 1.3), 0.3); arrow(q, (1.1, 1.3), (0, -0.55))
    dim(q, (1.65, 0.5), (1.65, 1.3), r"$d$"); q.plot([1.1, 1.65], [1.3, 1.3], ":", c="0.5", lw=0.6)
    q.text(1.2, 0.68, r"$\bm F$", fontsize=fs)
    sphere(q, (2.75, 2.1), 0.3); arrow(q, (2.75, 2.1), (0, 0.55))
    dim(q, (3.3, 2.1), (3.3, 2.9), r"$d$"); q.plot([2.75, 3.3], [2.1, 2.1], ":", c="0.5", lw=0.6)
    q.text(2.85, 2.55, r"$\bm F$", fontsize=fs)


def pair(q):
    """two spheres pulled by equal forces along (left) or across (right) their line of centres"""
    setup(q)
    q.add_patch(Rectangle((0.2, 0.25), 3.6, 2.7, fill=False, ec="0.5", ls=":", lw=0.7))
    for p in ((0.95, 1.05), (0.95, 2.15)):
        sphere(q, p, 0.25); arrow(q, p, (0, -0.42))
    dim(q, (0.5, 1.05), (0.5, 2.15), r"$r$", off=(-0.2, 0))
    for p in ((2.35, 1.6), (3.35, 1.6)):
        sphere(q, p, 0.25); arrow(q, p, (0, -0.42))
    dim(q, (2.35, 2.05), (3.35, 2.05), r"$r$", off=(-0.04, 0.08))
    q.text(1.08, 0.62, r"$\bm F$", fontsize=fs)


def contact(q):
    """sphere of radius a pulled towards a no-slip wall, centre at distance d, small gap d - a"""
    setup(q)
    wall(q, 0.6, 0.3, 3.7)
    c = np.array([1.7, 0.6 + 0.9 + 0.12])
    sphere(q, c, 0.9); arrow(q, c, (0, -0.6))
    q.text(c[0] + 0.1, c[1] - 0.45, r"$\bm F$", fontsize=fs)
    q.plot([c[0], c[0] + 0.9 * np.cos(0.7)], [c[1], c[1] + 0.9 * np.sin(0.7)], "k-", lw=0.6, zorder=4)
    q.text(c[0] + 0.25, c[1] + 0.38, r"$a$", fontsize=fs, zorder=4)
    dim(q, (3.0, 0.6), (3.0, c[1]), r"$d$"); q.plot([c[0], 3.0], [c[1], c[1]], ":", c="0.5", lw=0.6)


def squirmer_field(q):
    """flow around one squirmer of direction e in a periodic cube, sampled along three rays"""
    setup(q)
    q.add_patch(Rectangle((0.2, 0.25), 3.6, 2.7, fill=False, ec="0.5", ls=":", lw=0.7))
    c = np.array([1.2, 1.0])
    sphere(q, c, 0.3, fc="0.85"); arrow(q, c, (0.65, 0), c=CE)
    q.text(c[0] + 0.45, c[1] + 0.1, r"$\bm e$", fontsize=fs, color=CE)
    for th, lab in ((0, r"$0^\circ$"), (45, r"$45^\circ$"), (90, r"$90^\circ$")):
        t = np.radians(th); d = np.array([np.cos(t), np.sin(t)])
        q.plot(*np.array([c + 0.45 * d, c + 1.55 * d]).T, "--", c="0.5", lw=0.6)
        for rr in np.linspace(0.6, 1.5, 5):
            q.plot(*(c + rr * d), ".", c=CS, ms=3)
        q.text(*(c + 1.68 * d + [-0.12 if th == 90 else 0.0, -0.06 if th == 0 else 0.0]), lab, fontsize=fs - 0.5)


def squirmer_boundaries(q, w=8.0):
    """squirmer tilted by 30 degrees at distance d above the wall (left) or below the free surface (right)"""
    setup(q, w, 3.2)
    wall(q, 0.5, 0.3, 3.7); free(q, 2.9, 4.3, 7.7)
    t = np.radians(30)
    for p, x0, y0 in ((np.array([1.7, 1.4]), 1.0, 0.5), (np.array([5.7, 2.0]), 5.0, 2.9)):
        sphere(q, p, 0.3, fc="0.85"); arrow(q, p, 0.7 * np.array([np.cos(t), np.sin(t)]), c=CE)
        q.plot([p[0], p[0] + 0.85], [p[1], p[1]], ":", c="0.5", lw=0.6)
        q.text(p[0] + 0.78, p[1] + 0.12, r"$\theta=30^\circ$", fontsize=fs - 0.5)
        q.text(p[0] + 0.05, p[1] + 0.42, r"$\bm e$", fontsize=fs, color=CE)
        dim(q, (x0, y0), (x0, p[1]), r"$d$", off=(-0.27, 0))


def accumulation(q, seed=3):
    """vertical plane of gyrotactic swimmers between a no-slip bottom and the free surface, periodic in x"""
    w, h, y0, y1 = 8.3, 2.3, 0.3, 2.0
    setup(q, w, h); q.set_ylim(-0.25, 2.75)
    wall(q, y0, 0.3, 7.2, step=0.3); free(q, y1, 0.3, 7.2)
    for x in (0.3, 7.2):
        q.plot([x, x], [y0, y1], ":", c="0.5", lw=0.7)
    rng = np.random.default_rng(seed)
    n = 70
    ys = y1 - 0.08 - rng.exponential(0.35, 4 * n)
    ys = ys[ys > y0 + 0.08][:n]
    xs = rng.uniform(0.45, 7.05, len(ys))
    for x, y in zip(xs, ys):
        t = np.radians(90 + rng.normal(0, 30))
        q.add_patch(Circle((x, y), 0.045, fc="0.6", ec="k", lw=0.3, zorder=3))
        arrow(q, (x, y), 0.16 * np.array([np.cos(t), np.sin(t)]), c=CE, lw=0.6, ms=4)
    arrow(q, (7.95, 1.45), (0, -0.55), c="k", lw=0.8)
    q.text(8.0, 1.05, r"$\bm g$", fontsize=fs)
    dim(q, (0.3, 2.35), (7.2, 2.35), r"$L_x$", off=(-0.1, 0.07))
    dim(q, (7.45, y0), (7.45, y1), r"$H$", off=(0.06, -0.05))


def label(ax, lab, x=0.0, y=1.0):
    ax.text(x, y, r"(\textit{%s})" % lab if plotstyle.mpl.rcParams["text.usetex"] else "(%s)" % lab,
            transform=ax.transAxes, va="bottom")


def label_row(fig, axes, labels, x=None, dy=0.04):
    """panel labels on one line (figure coordinates), above the tallest axes of the row; call after tight_layout"""
    top = max(a.get_position().y1 + dy * a.get_position().height for a in axes)
    for a, lab in zip(axes, labels):
        x0 = a.get_position().x0 if x is None else x
        fig.text(x0 - 0.045 if a.axison else x0, top, r"(\textit{%s})" % lab if plotstyle.mpl.rcParams["text.usetex"]
                 else "(%s)" % lab, va="bottom")

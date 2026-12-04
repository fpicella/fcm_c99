"""plotstyle.py -- common figure style of the repository: JFM-like (serif LaTeX text with the newtx
fonts, inward ticks on all sides) and colour-blind safe colours (viridis samples and black; the
matplotlib colours 'C0'...'C9' are remapped, so every script keeps its own markers and line styles).
Import it right after matplotlib.  Set NO_TEX=1 to render without a LaTeX installation."""
import os
import matplotlib as mpl
from cycler import cycler

_v = mpl.colormaps['viridis']
COLORS = [_v(0.28), _v(0.60), _v(0.80), _v(0.02), '0.45', _v(0.42), _v(0.15), _v(0.70), '0.7', _v(0.90)]
mpl.rcParams.update({
    'text.usetex': not os.environ.get('NO_TEX'),
    'text.latex.preamble': r'\usepackage{newtxtext}\usepackage{newtxmath}',
    'font.family': 'serif',
    'axes.prop_cycle': cycler(color=COLORS),
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'axes.titlesize': 'medium', 'legend.frameon': False, 'image.cmap': 'viridis',
})

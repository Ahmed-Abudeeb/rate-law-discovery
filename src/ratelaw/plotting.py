"""Shared figure style: one categorical order, one sequential ramp, recessive chrome.

Colours are a validated categorical palette (fixed order, never cycled; colour
follows the entity -- e.g. a method keeps its colour in every figure) and a
single-hue blue ramp for magnitudes (success rates, errors).
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# categorical slots, fixed order
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

# fixed colour per method (colour follows the entity)
METHOD_COLORS = {
    "sindy-fd": COLORS[1],
    "sindy-sg": COLORS[3],
    "sindy-spline": COLORS[4],
    "sindy-integral": COLORS[0],
    "enumeration": COLORS[2],
    "pysr": COLORS[6],
}
METHOD_LABELS = {
    "sindy-fd": "SINDy, finite differences",
    "sindy-sg": "SINDy, Savitzky-Golay",
    "sindy-spline": "SINDy, smoothing spline",
    "sindy-integral": "SINDy, integral (weak) form",
    "enumeration": "Mass-action enumeration",
    "pysr": "Symbolic regression (PySR)",
}

# sequential single-hue ramp (light -> dark blue), lightest step = "near zero"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)


def style() -> None:
    """Apply the project-wide matplotlib style."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "text.color": TEXT,
        "font.size": 10,
        "axes.titlesize": 11,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "savefig.bbox": "tight",
    })

"""Shared chart style so every figure looks consistent."""
import matplotlib.pyplot as plt

# Fixed categorical order (colorblind-checked palette); assign in order, never cycle
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "lines.linewidth": 2, "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=SERIES),
    })

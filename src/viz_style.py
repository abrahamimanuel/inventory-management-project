"""Shared matplotlib style for every report and slide figure.

Uses a validated colour-blind-safe categorical palette. Colours follow the
*entity* (policy, stage, split) and never its rank, so a policy keeps one colour
in every figure.
"""
import matplotlib as mpl

INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

POLICY_COLORS = {
    "PPO (RL)": SERIES[0],
    "(s, S)": SERIES[1],
    "(s, Q)": SERIES[2],
    "Base-stock": SERIES[3],
    "Pass-through": SERIES[4],
    "(s, S)-robust": SERIES[5],
    "PPO-robust": SERIES[6],
    "MARL (decentralized)": SERIES[7],
    # palette is full: the communication variant shares MARL's hue and is told apart by
    # hatching (bars) or marker shape (scatter); see POLICY_HATCH
    "MARL + attention comm": SERIES[7],
    "MARL + comm (lr 3e-4)": SERIES[7],
    "MARL (lr decay)": SERIES[7],
    "MARL + comm (lr decay)": SERIES[7],
    "MARL + comm (lr decay, msg 16)": SERIES[7],
    # teammates' methods (src/teammates): share a hue with a related policy, told apart by
    # dashes (lines) or hatching (bars)
    "PPO (raw quantity)": SERIES[6],
    "Echelon-HAPPO": SERIES[5],
    "Echelon (s,S) rule": SERIES[5],
    "(s,Q) low-bullwhip rule": SERIES[2],
    "(s,S) low-bullwhip rule": SERIES[1],
}
POLICY_HATCH = {"MARL (lr decay)": "xxxx", "MARL + attention comm": "////", "MARL + comm (lr 3e-4)": "////",
                "MARL + comm (lr decay)": "\\\\\\\\", "MARL + comm (lr decay, msg 16)": "...."}
# line style per policy in line charts (solid when not listed)
LINE_DASH = {**{p: "dash" for p in POLICY_HATCH}, "PPO (raw quantity)": "dash",
             "Echelon-HAPPO": "dash", "Echelon (s,S) rule": "dot",
             "(s,Q) low-bullwhip rule": "dot", "(s,S) low-bullwhip rule": "dot"}
TEAM_HATCH = {"MARL + attention comm": "/", "PPO (raw quantity)": "", "Echelon-HAPPO": "",
              "Echelon (s,S) rule": "x", "(s,Q) low-bullwhip rule": "x", "(s,S) low-bullwhip rule": "x"}
STAGE_COLORS = {"Demand": "#9c9c9c", "Retailer": SERIES[0], "Warehouse": SERIES[1], "Factory": SERIES[2]}
SPLIT_SHADE = {"train": "#f3f3f3", "val": "#e3e3e3", "test": "#d0d0d0"}
# Products and demand classes (EDA and cross-product figures, which never show policy colours).
# Each study product wears the colour of its demand class.
PATTERN_COLORS = {"Smooth": SERIES[0], "Erratic": SERIES[1], "Intermittent": SERIES[2], "Lumpy": SERIES[3]}
SKU_COLORS = {"SKU_1": PATTERN_COLORS["Smooth"], "SKU_2": PATTERN_COLORS["Erratic"],
              "SKU_3": PATTERN_COLORS["Intermittent"]}


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 1.6,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })

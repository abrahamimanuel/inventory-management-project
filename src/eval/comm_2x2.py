"""Validation 2x2 behind Table 7 (bottom): communication x learning-rate schedule.

Reads results/val_control_summary.csv (plain MARL at both learning rates, and the selected
communication variant) and results/comm_selection_val.csv (every communication variant, mean
over its 3 seeds). Validation only. Writes results/val_comm_2x2.csv.

Usage:  python -m src.eval.comm_2x2
"""
from __future__ import annotations

import pandas as pd

from src.utils import RESULTS


def main():
    ctrl = pd.read_csv(RESULTS / "val_control_summary.csv").set_index("policy")["total_cost"]
    comm = pd.read_csv(RESULTS / "comm_selection_val.csv").set_index("tag")["mean"]
    rows = [
        ("no communication", "lr 3e-4", ctrl["MARL (decentralized)"]),
        ("no communication", "lr decay 1e-4->1e-5", ctrl["MARL (lr decay)"]),
        ("attention communication", "lr 3e-4", comm["marl_comm"]),
        ("attention communication", "lr decay 1e-4->1e-5", comm["marl_comm_lr"]),
    ]
    out = pd.DataFrame(rows, columns=["agents", "learning_rate", "val_total_cost"])
    out.to_csv(RESULTS / "val_comm_2x2.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

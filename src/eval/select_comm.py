"""Pick the attention-communication MARL variant on VALIDATION (never on test).

Reads results/{prefix}_kpis_raw.csv (from src.eval.evaluate on the validation split with all
communication variants), averages total cost per variant over its training seeds and
lead-time draws, and writes the cheapest to results/selected_comm.json. From then on that
variant is labelled "MARL + attention comm" in every table and figure.

Usage:  python -m src.eval.select_comm --prefix val_comm_all
"""
from __future__ import annotations

import argparse
import json
import re

import pandas as pd

from src.utils import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="val_comm_all")
    args = ap.parse_args()
    assert args.prefix.startswith("val"), "selection must use the validation split"

    raw = pd.read_csv(RESULTS / f"{args.prefix}_kpis_raw.csv").dropna(subset=["model"])
    raw["tag"] = raw["model"].map(lambda m: re.match(r"ppo_(.+)_seed\d+$", m).group(1))
    comm = raw[raw["tag"].str.startswith("marl_comm")]
    per_seed = comm.groupby(["tag", "model"])["total_cost"].mean()
    table = per_seed.groupby("tag").agg(["mean", "std", "min", "max"]).sort_values("mean")
    print("Validation cost per communication variant (mean over seeds; std / min / max across seeds):")
    print(table.round(0).to_string())
    best = table.index[0]
    (RESULTS / "selected_comm.json").write_text(json.dumps({"comm_tag": best}, indent=2))
    table.to_csv(RESULTS / "comm_selection_val.csv")
    print(f"\nselected: {best}  -> results/selected_comm.json")


if __name__ == "__main__":
    main()

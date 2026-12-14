"""Single-agent vs multi-agent: split PPO's advantage into "learning" and "information sharing".

  (s, S)          decentralised classical rule      (each tier sees only local info)
  MARL            decentralised learned policy      (each tier sees only local info)
  PPO (RL)        centralised learned policy        (one planner sees the whole chain)

  value of learning           = cost[(s, S)] - cost[MARL]        same information, rule vs AI
  value of information sharing = cost[MARL]   - cost[PPO (RL)]    same AI, local vs full view

If "MARL + attention comm" (variant A: tiers exchange learned messages) is in the file, the
information-sharing part is split further:
  value of communication      = cost[MARL] - cost[MARL + comm]    agents talk, still act locally
  remaining gap to central    = cost[MARL + comm] - cost[PPO (RL)]

Reads results/{prefix}_kpis_raw.csv (written by src.eval.evaluate) and writes
results/{prefix}_marl_compare.csv and figures/{prefix}_marl_compare.png.

Usage:  python -m src.eval.marl_compare --prefix test
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import viz_style as vs
from src.utils import FIGURES, RESULTS

COMM = "MARL + attention comm"
POLS = ["(s, S)", "MARL (decentralized)", COMM, "PPO (RL)"]
SHORT = {"(s, S)": "(s, S)\nlocal rule", "MARL (decentralized)": "MARL\nlocal AI",
         COMM: "MARL + comm\nlocal AI, talking", "PPO (RL)": "PPO\ncentral AI"}
STAGES = ["Retailer", "Warehouse", "Factory"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="test")
    args = ap.parse_args()

    raw = pd.read_csv(RESULTS / f"{args.prefix}_kpis_raw.csv")
    raw = raw[raw["policy"].isin(POLS)]
    pols = [p for p in POLS if p in set(raw["policy"])]
    cols = ["total_cost", "holding_cost", "backlog_cost", "order_cost", "fill_rate"] + \
           [f"bullwhip_weekly_{s}" for s in STAGES] + [f"avg_on_hand_{s}" for s in STAGES]
    g = raw.groupby("policy")
    tab = g[cols].mean().reindex(pols)
    tab.insert(1, "total_cost_ci95", g["total_cost"].apply(lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x))).reindex(pols))
    if "model" in raw:
        per_seed = raw.dropna(subset=["model"]).groupby(["policy", "model"])["total_cost"].mean()
        tab["seed_spread_%"] = (per_seed.groupby("policy").agg(lambda s: 100 * (s.max() - s.min()) / s.mean())
                                .reindex(pols))
    tab.to_csv(RESULTS / f"{args.prefix}_marl_compare.csv")

    c = tab["total_cost"]
    learn = c["(s, S)"] - c["MARL (decentralized)"]
    info = c["MARL (decentralized)"] - c["PPO (RL)"]
    total = c["(s, S)"] - c["PPO (RL)"]
    print(tab[["total_cost", "total_cost_ci95", "fill_rate"] + [f"bullwhip_weekly_{s}" for s in STAGES]]
          .round(3).to_string())
    print(f"\nTotal PPO advantage over (s, S): {total:,.0f}  ({100 * total / c['(s, S)']:.1f}%)")
    print(f"  value of learning           : {learn:,.0f}  ({100 * learn / total:.0f}% of the advantage)")
    print(f"  value of information sharing: {info:,.0f}  ({100 * info / total:.0f}% of the advantage)")
    if COMM in pols:
        comm = c["MARL (decentralized)"] - c[COMM]
        rest = c[COMM] - c["PPO (RL)"]
        print(f"    of which communication    : {comm:,.0f}  ({100 * comm / total:.0f}% of the advantage)")
        print(f"    remaining gap to central  : {rest:,.0f}  ({100 * rest / total:.0f}% of the advantage)")

    vs.apply()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.45 * len(pols) + 1.3), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    y = np.arange(len(pols))
    ax.barh(y, c.to_numpy() / 1e3, color=[vs.POLICY_COLORS[p] for p in pols], height=0.6,
            hatch=[vs.POLICY_HATCH.get(p, "") for p in pols], edgecolor="white", linewidth=0)
    for i, p in enumerate(pols):
        ax.text(c[p] / 1e3 + 3, i, f"{c[p] / 1e3:,.0f}k  (fill {100 * tab.loc[p, 'fill_rate']:.1f}%)",
                va="center", fontsize=8)
    ax.set_yticks(y, [SHORT[p] for p in pols])
    ax.invert_yaxis()
    ax.set_xlim(0, c.max() / 1e3 * 1.45)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    period = "validation" if args.prefix.startswith("val") else "test"
    ax.set_xlabel(f"Total cost on {period} period (thousands)")
    ax.set_title("Cost: rule vs local AI vs central AI")

    ax = axes[1]
    w = 0.8 / len(pols)
    x = np.arange(len(STAGES))
    for j, p in enumerate(pols):
        ax.bar(x + (j - (len(pols) - 1) / 2) * w, [tab.loc[p, f"bullwhip_weekly_{s}"] for s in STAGES],
               width=w * 0.92, color=vs.POLICY_COLORS[p], hatch=vs.POLICY_HATCH.get(p, ""),
               edgecolor="white", linewidth=0, label=p)
    ax.axhline(1, color=vs.INK2, lw=0.8, ls="--")
    ax.set_xticks(x, STAGES)
    ax.set_title("Weekly bullwhip ratio")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{args.prefix}_marl_compare.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

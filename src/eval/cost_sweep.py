"""Cost-ratio sensitivity: re-optimise every policy for each retailer stock-out penalty.

For each ratio b_R / h_R in RATIOS (default config uses 10):
  1. re-tune the classical baselines on TRAIN       (results/baseline_params_b{r}.json)
  2. retrain PPO on TRAIN, select on VAL             (models/ppo_b{r}_seed0, order-up-to action)
  3. evaluate everything on the chosen split
The default ratio (10) reuses the validation-selected main PPO and the default baselines.

Usage:
  python -m src.eval.cost_sweep --stage train          # tuning + PPO for every ratio
  (src.run_all runs the same jobs at low priority, in its baselines and variants stages)
  python -m src.eval.cost_sweep --stage eval --split test
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd

from src import viz_style as vs
from src.eval.evaluate import run, selected_main_tag
from src.utils import FIGURES, RESULTS, ROOT, load_config, override

RATIOS = [2, 5, 10, 20, 50]


def cost_set(cfg, r):
    b = list(cfg["costs"]["backlog"])
    b[0] = float(r) * cfg["costs"]["holding"][0]
    return b


def train(timesteps: int, trials: int, parallel: int):
    cfg = load_config()
    py = sys.executable
    jobs = []
    for r in RATIOS:
        if r == 10:          # identical to the default config: reuse main models/params
            continue
        s = f"costs.backlog={cost_set(cfg, r)}"
        jobs.append([py, "-W", "ignore", "-m", "src.baselines.tune_baselines", "--trials", str(trials),
                     "--tag", f"b{r}", "--set", s])
        jobs.append([py, "-W", "ignore", "-m", "src.rl.train_ppo", "--timesteps", str(timesteps),
                     "--tag", f"b{r}", "--seed", "0", "--action-mode", "order_up_to", "--set", s])
    running = []
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    for j in jobs:
        log = open(RESULTS / "logs" / f"sweep_{j[4].split('.')[-1]}_{j[j.index('--tag') + 1]}.log", "w")
        running.append(subprocess.Popen(j, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
        while sum(p.poll() is None for p in running) >= parallel:
            running[[p.poll() is None for p in running].index(True)].wait()
    for p in running:
        p.wait()
    print("sweep training finished")


def evaluate_sweep(split: str):
    cfg0 = load_config()
    rows = []
    for r in RATIOS:
        cfg = override(cfg0, **{"costs.backlog": cost_set(cfg0, r)})
        tag, btag = (selected_main_tag(), "default") if r == 10 else (f"b{r}", f"b{r}")
        s = run(cfg, split, [tag], btag, out_prefix=f"sweep_b{r}_{split}", make_figures=False, verbose=False)
        # every ratio uses the same order-up-to PPO design, so label it uniformly
        s = s.rename(index={i: "PPO (RL)" for i in s.index if i.startswith("PPO")})
        for pol, row in s.iterrows():
            rows.append({"ratio": r, "policy": pol, "total_cost": row["total_cost"],
                         "fill_rate": row["fill_rate"], "gap_vs_best_baseline_%": row["cost_vs_best_baseline_%"]})
        print(f"b/h = {r:>3}: PPO vs best baseline {s.loc['PPO (RL)', 'cost_vs_best_baseline_%']:+.1f}%")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / f"cost_sweep_{split}.csv", index=False)
    plot(res, FIGURES / f"cost_sweep_{split}.png")


def plot(res, path):
    vs.apply()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    pols = [p for p in res["policy"].unique() if p != "Pass-through"]
    for p in pols:
        g = res[res["policy"] == p]
        c = vs.POLICY_COLORS.get(p)
        axes[0].plot(g["ratio"], g["total_cost"] / 1e3, marker="o", ms=5, color=c, label=p)
        axes[1].plot(g["ratio"], 100 * g["fill_rate"], marker="o", ms=5, color=c, label=p)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(RATIOS, [str(r) for r in RATIOS])
        ax.minorticks_off()
        ax.set_xlabel("Stock-out penalty / holding cost (retailer)")
    axes[0].set_title("Total cost (thousands)")
    axes[1].set_title("Same-day fill rate (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(pols), loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval"], required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "train":
        train(args.timesteps, args.trials, args.parallel)
    else:
        evaluate_sweep(args.split)


if __name__ == "__main__":
    main()

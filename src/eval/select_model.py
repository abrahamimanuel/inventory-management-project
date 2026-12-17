"""Pick the main PPO action design using validation data only (the test split stays untouched).

Rule (fixed before looking at results): re-score every trained seed of each candidate
design on the full validation period with ``eval.n_seeds`` lead-time draws. The design
with the lower mean total cost across its seeds becomes the main model.

Usage:  python -m src.eval.select_model --candidates main abl_oul
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.eval.evaluate import env_kwargs_for, load_ppo_models
from src.eval.metrics import evaluate
from src.rl.policies import RLPolicy
from src.utils import RESULTS, get_splits, load_config, make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", default=["main", "abl_oul"])
    args = ap.parse_args()

    cfg = load_config()
    splits = get_splits(cfg)
    seeds = list(range(cfg["eval"]["n_seeds"]))
    rows = []
    for tag in args.candidates:
        for name, model, a, _ in load_ppo_models(tag):
            env_fn = lambda a=a: make_env(cfg, "val", splits, **env_kwargs_for(a))
            df = evaluate(env_fn, RLPolicy(model), seeds)
            rows.append({"design": tag, "action_mode": a["action_mode"], "model": name,
                         "val_cost": df["total_cost"].mean(), "fill_rate": df["fill_rate"].mean(),
                         "bullwhip_weekly_Factory": df["bullwhip_weekly_Factory"].mean()})
            print(f"{name:<24} val cost {rows[-1]['val_cost']:>10,.0f}  fill {rows[-1]['fill_rate']:.3f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "model_selection_val.csv", index=False)
    summary = res.groupby(["design", "action_mode"])[["val_cost", "fill_rate"]].agg(["mean", "std"])
    print("\n" + summary.round(3).to_string())
    winner = res.groupby("design")["val_cost"].mean().idxmin()
    (RESULTS / "selected_model.json").write_text(json.dumps({"main_tag": winner}, indent=2))
    print(f"\nSelected main design (lowest mean validation cost): {winner}")


if __name__ == "__main__":
    main()

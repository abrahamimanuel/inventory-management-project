"""Rolling-window classical baselines: the part of PPO's gain that only comes from tracking the demand level.

The tuned base-stock, (s, Q) and (s, S) rules set their levels in days of mean demand, and the
mean is frozen at the calibration value. When demand shifts (SKU_2 sells 42% less in the test
period) a frozen rule keeps stocking for the old level, while PPO sees recent demand in its
observation. Here each tuned rule keeps its days-of-cover parameters, but the demand level is
re-estimated every day as the mean of the last W days of observed sales, the same history PPO
sees (seeded with the calibration mean at the start, as for PPO). This is how such rules are
usually run in practice: fixed cover targets, rolling demand forecast.

Protocol: the rule and the window W are chosen per product on validation; the choice is then
scored on test once. The full grid is saved as well.

Writes results/<SKU>/rolling_{val,test}_summary.csv and results/report_rolling_baseline.csv.

Usage:  python -m src.eval.rolling_baseline
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.baselines.tune_baselines import build_policies
from src.eval.metrics import evaluate
from src.utils import ROOT, get_splits, load_config, make_env, sku_dirs, sku_list

WINDOWS = (28, 56, 91, 182)
CLASSICAL = ("Base-stock", "(s, Q)", "(s, S)")


class Rolling:
    """Run a classical rule with the demand level set to the mean of the last `window` days."""

    def __init__(self, inner, window: int):
        self.inner, self.window = inner, window
        self.base = inner.name
        self.name = f"{inner.name} rolling {window}d"

    def act(self, env) -> np.ndarray:
        mu0 = env.mu
        env.mu = max(float(np.mean(env.demand_hist[-self.window:])), 1e-3)
        try:
            return self.inner.act(env)
        finally:
            env.mu = mu0


def policies_for(sku: str) -> list:
    res = sku_dirs(sku)[0]
    fixed = [p for p in build_policies(json.loads((res / "baseline_params_default.json").read_text()))
             if p.name in CLASSICAL]
    return fixed + [Rolling(p, w) for p in fixed for w in WINDOWS]


def score(cfg: dict, splits: dict, split: str, pols: list) -> pd.DataFrame:
    seeds = list(range(cfg["eval"]["n_seeds"]))
    rows = []
    for p in pols:
        df = evaluate(lambda: make_env(cfg, split, splits), p, seeds)
        n = len(df)
        rows.append({"policy": p.name, "rule": getattr(p, "base", p.name),
                     "window": getattr(p, "window", np.nan),
                     "total_cost": df["total_cost"].mean(),
                     "total_cost_ci95": 1.96 * df["total_cost"].std(ddof=1) / np.sqrt(n),
                     "fill_rate": df["fill_rate"].mean(),
                     "avg_on_hand_total": df[[c for c in df if c.startswith("avg_on_hand_")]].sum(axis=1).mean(),
                     "bullwhip_weekly_Factory": df["bullwhip_weekly_Factory"].mean()})
    return pd.DataFrame(rows)


def main():
    out = []
    for sku in sku_list():
        cfg = load_config(sku=sku)
        splits = get_splits(cfg)
        res = sku_dirs(sku)[0]
        pols = policies_for(sku)
        val = score(cfg, splits, "val", pols)
        val.to_csv(res / "rolling_val_summary.csv", index=False)
        rolling_val = val[val["window"].notna()]
        pick = rolling_val.loc[rolling_val["total_cost"].idxmin()]          # chosen on validation
        test = score(cfg, splits, "test", pols)
        test.to_csv(res / "rolling_test_summary.csv", index=False)

        ppo_test = pd.read_csv(res / "test_summary.csv", index_col=0).loc["PPO (RL)"]
        ppo_val = pd.read_csv(res / "val_control_summary.csv", index_col=0).loc["PPO (RL)", "total_cost"]
        fixed_test = test[test["window"].isna()].set_index("policy")["total_cost"]
        fixed_val = val[val["window"].isna()].set_index("policy")["total_cost"]
        t = test.set_index("policy").loc[pick["policy"]]
        row = {
            "sku": sku, "item_id": cfg["data"]["item_id"], "pattern": cfg["data"]["pattern"],
            "rolling_pick": pick["policy"],
            "val_best_fixed": fixed_val.min(), "val_rolling": pick["total_cost"], "val_ppo": ppo_val,
            "test_best_fixed": fixed_test.min(), "test_best_fixed_name": fixed_test.idxmin(),
            "test_rolling": t["total_cost"], "test_rolling_ci95": t["total_cost_ci95"],
            "test_rolling_fill": t["fill_rate"], "test_ppo": ppo_test["total_cost"],
            "test_ppo_fill": ppo_test["fill_rate"],
        }
        row["test_rolling_vs_fixed_%"] = 100 * (row["test_rolling"] / row["test_best_fixed"] - 1)
        row["test_ppo_vs_fixed_%"] = 100 * (row["test_ppo"] / row["test_best_fixed"] - 1)
        row["test_ppo_vs_rolling_%"] = 100 * (row["test_ppo"] / row["test_rolling"] - 1)
        row["val_ppo_vs_rolling_%"] = 100 * (row["val_ppo"] / row["val_rolling"] - 1)
        # share of PPO's saving over the frozen rules that a rolling rule also captures
        row["gap_closed_by_rolling_%"] = 100 * (row["test_best_fixed"] - row["test_rolling"]) / (
            row["test_best_fixed"] - row["test_ppo"])
        out.append(row)

        print(f"\n=== {sku} {cfg['data']['item_id']} ({cfg['data']['pattern']}) ===")
        print("validation:")
        print(val.drop(columns=["rule", "window"]).round(3).to_string(index=False))
        print(f"picked on validation: {pick['policy']}")
        print("test:")
        print(test.drop(columns=["rule", "window"]).round(3).to_string(index=False))

    summary = pd.DataFrame(out)
    summary.to_csv(ROOT / "results" / "report_rolling_baseline.csv", index=False)
    cols = ["sku", "rolling_pick", "test_best_fixed", "test_rolling", "test_ppo",
            "test_rolling_vs_fixed_%", "test_ppo_vs_fixed_%", "test_ppo_vs_rolling_%",
            "val_ppo_vs_rolling_%", "gap_closed_by_rolling_%"]
    print("\n=== Summary (test; rolling rule picked on validation) ===")
    print(summary[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

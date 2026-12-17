"""Team comparison: our policies and the other team methods, all on our simulator and metrics.

Everyone is scored the same way: the product's full validation or test period, the same 30
lead-time seeds, total supply-chain cost in our cost units (95% CI), cost vs the best tuned
classical rule, fill rate, bullwhip and average stock. Learned methods: mean over their 3
training seeds (each seed also listed in team_{split}_seeds.csv).

  PPO (raw quantity)   raw order quantities, Geevers et al. (2024) settings   models/<SKU>/ppo_team_anh_seed*/
  Echelon-HAPPO        echelon (s,S) anchor + learned corrections             models/<SKU>/team_lars_seed*/
                       and its tuned anchor rule on its own (classical)       results/<SKU>/lars_anchor_params.json
  Low-bullwhip rules   (s,Q) and (s,S), textbook values + bullwhip-first      results/<SKU>/rule_based_params.json
                       validation tuning (src/teammates/rule_based.py)

Writes results/<SKU>/team_{split}_summary.csv, team_{split}_seeds.csv, team_{split}_kpis_raw.csv.
With --combine: results/report_team_comparison.csv (all products, test split).

Usage:  python -m src.teammates.evaluate_team --split test       (per product, INV_SKU)
        python -m src.teammates.evaluate_team --combine
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.eval.evaluate import all_baselines, env_kwargs_for, load_ppo_models
from src.eval.metrics import evaluate
from src.rl.policies import RLPolicy
from src.teammates import lars_env, rule_based
from src.utils import MODELS, RESULTS, ROOT, SKU, get_splits, load_config, make_env, sku_dirs, sku_list

SPLIT_NAME = {"val": "Validation", "test": "Testing"}
OURS = ["PPO (RL)", "MARL + attention comm"]
ANH, LARS, LARS_RULE = "PPO (raw quantity)", "Echelon-HAPPO", "Echelon (s,S) rule"
RULE_BASED = list(rule_based.NAMES.values())
TEAM = [ANH, LARS]
COLS = ["total_cost", "holding_cost", "backlog_cost", "order_cost", "fill_rate",
        "bullwhip_weekly_Retailer", "bullwhip_weekly_Warehouse", "bullwhip_weekly_Factory",
        "bullwhip_Factory", "avg_on_hand_Retailer", "avg_on_hand_Warehouse", "avg_on_hand_Factory"]


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def run(split: str) -> pd.DataFrame:
    cfg = load_config()
    splits = get_splits(cfg)
    seeds = list(range(cfg["eval"]["n_seeds"]))
    env_fn = lambda: make_env(cfg, split, splits)          # noqa: E731
    frames = []

    baselines = all_baselines()
    for pol in baselines:
        frames.append(evaluate(env_fn, pol, seeds))
    frames.append(evaluate(env_fn, lars_env.LarsPolicy(lambda ch: ch.orders_event(np.zeros(9)), LARS_RULE,
                                                       SPLIT_NAME[split], SKU), seeds))
    for pol in rule_based.load_policies():
        frames.append(evaluate(env_fn, pol, seeds))
    for name, model, args, label in load_ppo_models(["@main", "@comm", "team_anh"]):
        if label not in OURS + [ANH]:
            continue
        df = evaluate(lambda a=args: make_env(cfg, split, splits, **env_kwargs_for(a)), RLPolicy(model, label), seeds)
        df["model"] = name
        frames.append(df)

    from src.teammates.lars_train import load_model
    for d in sorted(MODELS.glob("team_lars_seed*")):
        if (d / "model.pt").exists():
            m = load_model(d / "model.pt")
            df = evaluate(env_fn, lars_env.LarsPolicy(m.predict_orders, LARS, SPLIT_NAME[split], SKU), seeds)
            df["model"] = d.name
            frames.append(df)

    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(RESULTS / f"team_{split}_kpis_raw.csv", index=False)
    g = raw.groupby("policy", sort=False)
    summary = g[COLS].mean()
    summary.insert(1, "total_cost_ci95", g["total_cost"].apply(ci95))
    summary["avg_on_hand_total"] = summary[["avg_on_hand_Retailer", "avg_on_hand_Warehouse",
                                            "avg_on_hand_Factory"]].sum(axis=1)
    classical = [p.name for p in baselines]
    best = summary.loc[classical, "total_cost"].idxmin()
    summary["best_classical"] = best
    summary["cost_vs_best_classical_%"] = 100 * (summary["total_cost"] / summary.loc[best, "total_cost"] - 1)
    summary["owner"] = ["Team method" if p in TEAM + [LARS_RULE] + RULE_BASED
                        else "Ours" if p in OURS else "Classical" for p in summary.index]
    summary.to_csv(RESULTS / f"team_{split}_summary.csv")

    per_seed = (raw.dropna(subset=["model"]).groupby(["policy", "model"], sort=False)
                .agg(total_cost=("total_cost", "mean"), fill_rate=("fill_rate", "mean")).reset_index())
    per_seed["cost_vs_best_classical_%"] = 100 * (per_seed["total_cost"] / summary.loc[best, "total_cost"] - 1)
    per_seed.to_csv(RESULTS / f"team_{split}_seeds.csv", index=False)

    show = ["total_cost", "total_cost_ci95", "cost_vs_best_classical_%", "fill_rate",
            "bullwhip_weekly_Factory", "avg_on_hand_total"]
    print(f"\n=== {SKU} {split.upper()} (best classical: {best}) ===")
    print(summary[show].round(2).to_string())
    print("\nper training seed:")
    print(per_seed.round(1).to_string(index=False))
    return summary


def combine(split: str = "test") -> pd.DataFrame:
    rows = []
    for sku in sku_list():
        res = sku_dirs(sku)[0]
        f = res / f"team_{split}_summary.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f, index_col=0)
        seeds = pd.read_csv(res / f"team_{split}_seeds.csv")
        rng = seeds.groupby("policy")["cost_vs_best_classical_%"].agg(["min", "max"])
        cfg = load_config(sku=sku)
        for p, r in s.iterrows():
            rows.append({"sku": sku, "item_id": cfg["data"]["item_id"], "pattern": cfg["data"]["pattern"],
                         "policy": p, "owner": r["owner"], "total_cost": r["total_cost"],
                         "total_cost_ci95": r["total_cost_ci95"], "cost_vs_best_classical_%": r["cost_vs_best_classical_%"],
                         "seed_min_%": rng["min"].get(p, np.nan), "seed_max_%": rng["max"].get(p, np.nan),
                         "fill_rate": r["fill_rate"], "bullwhip_weekly_Factory": r["bullwhip_weekly_Factory"],
                         "avg_on_hand_total": r["avg_on_hand_total"], "best_classical": r["best_classical"]})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / f"report_team_comparison{'' if split == 'test' else '_' + split}.csv", index=False)
    print(out[out["owner"] != "Classical"].round(1).to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--combine", action="store_true")
    args = ap.parse_args()
    if args.combine:
        combine("val")
        combine("test")
    else:
        run(args.split)


if __name__ == "__main__":
    main()

"""Stress tests for every method: ours and the other team methods, frozen, on the test period.

The same nine fixed scenarios as src.eval.sensitivity (lead-time changes, supplier disruptions,
demand shocks, an unseen product), the same 20 lead-time seeds, no re-tuning or retraining.
Learned methods: mean over their 3 training seeds. Each scenario is compared with the cheapest
of our three tuned classical rules (base-stock, (s,Q), (s,S)) in that scenario, the same
reference as the team comparison.

Unseen product: every method is scaled to the new product's mean demand (our rules and the RL
observations do this through env.mu; the unit parameters of Echelon-HAPPO and the low-bullwhip rules are scaled the same way).

Writes results/<SKU>/team_stress_test.csv (and _seeds.csv, one row per training seed).
With --combine: results/report_team_stress.csv (all products).

Usage:  python -m src.teammates.stress_team          (per product, INV_SKU)
        python -m src.teammates.stress_team --combine
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.eval import sensitivity
from src.eval.evaluate import all_baselines, env_kwargs_for, load_ppo_models
from src.eval.metrics import evaluate
from src.rl.policies import RLPolicy
from src.teammates import lars_env, rule_based
from src.utils import MODELS, RESULTS, ROOT, SKU, load_config, make_env, sku_dirs, sku_list

SPLIT = "test"
N_SEEDS = 20                       # as in the report's stress table
CLASSICAL = ["Base-stock", "(s, Q)", "(s, S)"]
LARS, LARS_RULE = "Echelon-HAPPO", "Echelon (s,S) rule"
RL_LABELS = ["PPO (RL)", "PPO-robust", "MARL + attention comm", "PPO (raw quantity)"]


TEAM_METHODS = ["PPO (raw quantity)", LARS, LARS_RULE, *rule_based.NAMES.values()]


def owner(p: str) -> str:
    if p in TEAM_METHODS:
        return "Team method"
    return "Classical" if p in CLASSICAL else "Ours"


def run() -> pd.DataFrame:
    cfg0 = load_config()
    seeds = list(range(N_SEEDS))
    rules = [p for p in all_baselines() if p.name in CLASSICAL] + rule_based.load_policies()
    models = [m for m in load_ppo_models(["@main", "robust", "@comm", "team_anh"]) if m[3] in RL_LABELS]
    from src.teammates.lars_train import load_model
    lars = [(d.name, load_model(d / "model.pt")) for d in sorted(MODELS.glob("team_lars_seed*"))
            if (d / "model.pt").exists()]

    rows, seed_rows = [], []
    for group, label, cfg, splits in sensitivity.scenarios(cfg0):
        env_fn = lambda c=cfg, s=splits, **kw: make_env(c, SPLIT, s, **kw)     # noqa: E731
        frames = [evaluate(env_fn, p, seeds) for p in rules]
        frames.append(evaluate(env_fn, lars_env.LarsPolicy(lambda ch: ch.orders_event(np.zeros(9)), LARS_RULE,
                                                           "Testing", SKU), seeds))
        for name, model, a, lab in models:
            df = evaluate(lambda a=a: env_fn(**env_kwargs_for(a)), RLPolicy(model, lab), seeds)
            df["model"] = name
            frames.append(df)
        for name, m in lars:
            df = evaluate(env_fn, lars_env.LarsPolicy(m.predict_orders, LARS, "Testing", SKU), seeds)
            df["model"] = name
            frames.append(df)
        raw = pd.concat(frames, ignore_index=True)
        g = raw.groupby("policy", sort=False)
        agg = g.agg(total_cost=("total_cost", "mean"), fill_rate=("fill_rate", "mean"),
                    bullwhip_weekly_Factory=("bullwhip_weekly_Factory", "mean")).reset_index()
        best = agg[agg["policy"].isin(CLASSICAL)].set_index("policy")["total_cost"]
        ref, ref_cost = best.idxmin(), best.min()
        agg["best_classical"] = ref
        agg["cost_vs_best_classical_%"] = 100 * (agg["total_cost"] / ref_cost - 1)
        agg.insert(0, "scenario", label)
        agg.insert(0, "group", group)
        agg["owner"] = agg["policy"].map(owner)
        rows.append(agg)
        per = (raw.dropna(subset=["model"]).groupby(["policy", "model"], sort=False)["total_cost"].mean()
               .reset_index())
        per["cost_vs_best_classical_%"] = 100 * (per["total_cost"] / ref_cost - 1)
        per.insert(0, "scenario", label)
        seed_rows.append(per)
        print(f"{label:<28} best rule {ref:<11}" + "  ".join(
            f"{p}: {v:+.1f}%" for p, v in zip(agg["policy"], agg["cost_vs_best_classical_%"])
            if p not in CLASSICAL), flush=True)

    res = pd.concat(rows, ignore_index=True)
    res.to_csv(RESULTS / f"team_stress_{SPLIT}.csv", index=False)
    pd.concat(seed_rows, ignore_index=True).to_csv(RESULTS / f"team_stress_{SPLIT}_seeds.csv", index=False)
    return res


def combine() -> pd.DataFrame:
    frames = []
    for sku in sku_list():
        f = sku_dirs(sku)[0] / f"team_stress_{SPLIT}.csv"
        if f.exists():
            cfg = load_config(sku=sku)
            frames.append(pd.read_csv(f).assign(sku=sku, item_id=cfg["data"]["item_id"],
                                                pattern=cfg["data"]["pattern"]))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(ROOT / "results" / "report_team_stress.csv", index=False)
    print(out.pivot_table(index="policy", columns="sku", values="cost_vs_best_classical_%",
                          aggfunc=lambda x: f"{(x < 0).sum()}/{len(x)} cheaper, worst {x.max():+.0f}%",
                          sort=False).to_string())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combine", action="store_true")
    args = ap.parse_args()
    combine() if args.combine else run()


if __name__ == "__main__":
    main()

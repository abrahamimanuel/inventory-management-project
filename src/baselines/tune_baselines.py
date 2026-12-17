"""Tune the base-stock, (s, Q) and (s, S) parameters by simulation on the training split (Optuna).

Common random numbers: every trial is scored on the same set of
(window start, lead-time seed) pairs, so differences between trials come from the
policy parameters and not from noise. Only the chosen parameters are scored on
validation. This script never reads the test split.

Usage:  python -m src.baselines.tune_baselines [--config configs/default.yaml] [--trials 300]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import optuna
import pandas as pd

from src.baselines.policies import SQ, BaseStock, PassThrough, sS
from src.eval.metrics import evaluate, kpis, run_episode
from src.utils import RESULTS, apply_sets, get_splits, load_config, make_env

optuna.logging.set_verbosity(optuna.logging.WARNING)


def train_score(policy, env, starts_seeds) -> float:
    return float(np.mean([kpis(run_episode(env, policy, seed, start))["total_cost"]
                          for start, seed in starts_seeds]))


def tune(cfg: dict, trials: int = 300, n_windows: int = 12, splits: dict | None = None,
         verbose: bool = True) -> dict:
    splits = splits or get_splits(cfg)
    env = make_env(cfg, "train", splits)
    rng = np.random.default_rng(cfg["seed"])
    max_start = len(splits["train"]["demand"]) - env.horizon
    crn = [(int(rng.integers(0, max_start + 1)), int(rng.integers(1e6))) for _ in range(n_windows)]
    hi = cfg["env"]["max_target_days"]

    def bs_obj(trial):
        S = [trial.suggest_float(f"S{i}", 0.0, hi[i]) for i in range(env.n)]
        return train_score(BaseStock(S), env, crn)

    def sq_obj(trial):
        s = [trial.suggest_float(f"s{i}", 0.0, hi[i]) for i in range(env.n)]
        # Q cannot exceed the per-day order capacity (larger values would just be clipped)
        Q = [trial.suggest_float(f"Q{i}", 0.5, float(env.max_order[i] / env.mu)) for i in range(env.n)]
        return train_score(SQ(s, Q), env, crn)

    def ss_obj(trial):
        S = [trial.suggest_float(f"S{i}", 0.0, hi[i]) for i in range(env.n)]
        frac = [trial.suggest_float(f"frac{i}", 0.0, 1.0) for i in range(env.n)]   # s = frac * S <= S
        return train_score(sS([f * x for f, x in zip(frac, S)], S), env, crn)

    out = {}
    for name, obj in (("base_stock", bs_obj), ("sq", sq_obj), ("sS", ss_obj)):
        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
        study.optimize(obj, n_trials=trials, show_progress_bar=False)
        out[name] = {"params": study.best_params, "train_cost": study.best_value}
        if verbose:
            print(f"{name:>10}: train cost {study.best_value:,.0f}  params "
                  f"{ {k: round(v, 2) for k, v in study.best_params.items()} }")
    return out


def build_policies(params: dict, n: int = 3) -> list:
    p_bs, p_sq, p_ss = params["base_stock"]["params"], params["sq"]["params"], params["sS"]["params"]
    S = [p_ss[f"S{i}"] for i in range(n)]
    return [PassThrough(),
            BaseStock([p_bs[f"S{i}"] for i in range(n)]),
            SQ([p_sq[f"s{i}"] for i in range(n)], [p_sq[f"Q{i}"] for i in range(n)]),
            sS([p_ss[f"frac{i}"] * S[i] for i in range(n)], S)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--set", nargs="*", default=[], help='config overrides, e.g. "costs.backlog=[20,3,2]"')
    args = ap.parse_args()

    cfg = apply_sets(load_config(args.config), args.set)
    splits = get_splits(cfg)
    params = tune(cfg, args.trials, splits=splits)

    (RESULTS).mkdir(exist_ok=True)
    with open(RESULTS / f"baseline_params_{args.tag}.json", "w") as f:
        json.dump(params, f, indent=2)

    seeds = list(range(cfg["eval"]["n_seeds"]))
    val = pd.concat([evaluate(lambda: make_env(cfg, "val", splits), p, seeds)
                     for p in build_policies(params)])
    val.to_csv(RESULTS / f"baseline_val_{args.tag}.csv", index=False)
    cols = ["total_cost", "holding_cost", "backlog_cost", "order_cost", "fill_rate",
            "bullwhip_Retailer", "bullwhip_Warehouse", "bullwhip_Factory"]
    print("\nValidation (mean over seeds):")
    print(val.groupby("policy", sort=False)[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()

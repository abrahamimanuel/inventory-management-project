"""Stress tests: how the trained and tuned policies cope with conditions they were not tuned for.

Policies are frozen (no re-tuning, no retraining) and evaluated on the test period under:
  * lead-time uncertainty: deterministic -> default -> high variance -> supplier disruptions
  * demand shocks: promotion spikes, sudden level shift, extra noise
  * distribution shift: the next study product (configs/default.yaml data.skus), never seen in
    training or tuning, scaled by its own calibration mean

The cost-ratio sweep, where policies are re-optimised for each cost structure, is
in ``src.eval.cost_sweep``.

Usage:  python -m src.eval.sensitivity --split test --tags abl_oul robust marl --extra-baseline-tags robust
"""
from __future__ import annotations

import argparse
import copy
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import viz_style as vs
from src.eval.evaluate import all_baselines, env_kwargs_for, load_ppo_models, selected_main_tag
from src.eval.metrics import evaluate
from src.rl.policies import RLPolicy
from src.utils import FIGURES, RESULTS, get_splits, load_config, make_env, override


SPLIT = "test"


def _shock(splits, fn, seed=123):
    s = copy.deepcopy(splits)
    rng = np.random.default_rng(seed)
    d = s[SPLIT]["demand"].astype(float)
    s[SPLIT]["demand"] = np.maximum(0, np.round(fn(d, rng))).astype(np.int64)
    return s


def promo_spikes(d, rng):
    m = rng.random(len(d)) < 0.05
    return np.where(m, d * 2.5, d)


def level_shift(d, rng):
    out = d.copy()
    out[len(d) // 3:] *= 1.3
    return out


def extra_noise(d, rng):
    return d * rng.lognormal(0, 0.3, len(d))


def scenarios(cfg):
    base = get_splits(cfg)
    lt = cfg["env"]["lead_time"]
    yield "Lead time", "Deterministic", override(cfg, **{"env.lead_time": [
        {"min": round((x["min"] + x["max"]) / 2), "max": round((x["min"] + x["max"]) / 2)} for x in lt]}), base
    yield "Lead time", "Default (trained)", cfg, base
    yield "Lead time", "High variance", override(cfg, **{"env.lead_time": [
        {"min": 1, "max": 5}, {"min": 1, "max": 8}, {"min": 2, "max": 12}]}), base
    yield "Lead time", "Disruptions 5%", override(cfg, **{"env.disruption.prob": 0.05}), base
    yield "Lead time", "Disruptions 15%", override(cfg, **{"env.disruption.prob": 0.15}), base
    yield "Demand", "Promotion spikes", cfg, _shock(base, promo_spikes)
    yield "Demand", "+30% level shift", cfg, _shock(base, level_shift)
    yield "Demand", "Extra noise", cfg, _shock(base, extra_noise)
    d = cfg["data"]
    yield "Distribution shift", f"New SKU ({d['shift_item_id']})", cfg, get_splits(cfg, d["shift_item_id"], d["shift_store_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tags", nargs="+", default=None, help="default: selected main design + robust")
    ap.add_argument("--baseline-tag", default="default")
    ap.add_argument("--extra-baseline-tags", nargs="*", default=[])
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--split", default="test", help="use 'val' while developing; 'test' for the final report")
    ap.add_argument("--out-prefix", default="sensitivity",
                    help="writes results/{prefix}_{split}.csv; change it to keep the main results intact")
    args = ap.parse_args()
    global SPLIT
    SPLIT = args.split

    cfg0 = load_config(args.config)
    baselines = [p for p in all_baselines(args.baseline_tag, args.extra_baseline_tags)
                 if p.name != "Pass-through"]
    models = load_ppo_models(args.tags or [selected_main_tag(), "robust"])
    seeds = list(range(args.n_seeds))

    rows = []
    for group, label, cfg, splits in scenarios(cfg0):
        frames = [evaluate(lambda: make_env(cfg, SPLIT, splits), p, seeds) for p in baselines]
        for name, model, a, pol_label in models:
            frames.append(evaluate(lambda: make_env(cfg, SPLIT, splits, **env_kwargs_for(a)),
                                   RLPolicy(model, name=pol_label), seeds))
        df = pd.concat(frames)
        agg = df.groupby("policy", sort=False).agg(
            total_cost=("total_cost", "mean"), fill_rate=("fill_rate", "mean"),
            bullwhip_weekly_Factory=("bullwhip_weekly_Factory", "mean")).reset_index()
        ref = agg.loc[agg["policy"] == "(s, S)", "total_cost"].item()
        agg["cost_index_vs_sS"] = 100 * agg["total_cost"] / ref
        agg.insert(0, "scenario", label)
        agg.insert(0, "group", group)
        rows.append(agg)
        others = "  ".join(f"{r.policy}: {r.cost_index_vs_sS - 100:+6.1f}% (fill {r.fill_rate:.3f})"
                           for r in agg.itertuples() if r.policy != "(s, S)")
        print(f"{group:>18} | {label:<26} vs (s,S) [fill {agg.loc[agg['policy'] == '(s, S)', 'fill_rate'].item():.3f}]: "
              f"{others}", flush=True)

    res = pd.concat(rows, ignore_index=True)
    res.to_csv(RESULTS / f"{args.out_prefix}_{SPLIT}.csv", index=False)
    plot(res, FIGURES / f"{args.out_prefix}_{SPLIT}.png")


def plot(res: pd.DataFrame, path):
    vs.apply()
    scen = list(dict.fromkeys(res["scenario"]))
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(scen) + 1.2))
    y = {s: i for i, s in enumerate(scen)}
    # shape as a second channel so policies stay distinguishable without relying on colour
    markers = {"(s, S)": "o", "(s, Q)": "s", "Base-stock": "D", "(s, S)-robust": "v",
               "PPO (RL)": "*", "PPO-robust": "P", "MARL (decentralized)": "X",
               "MARL + attention comm": "h"}
    for pol, g in res.groupby("policy", sort=False):
        m = markers.get(pol, "o")
        ax.scatter(g["cost_index_vs_sS"], g["scenario"].map(y), s=90 if m == "*" else 45, marker=m, label=pol,
                   color=vs.POLICY_COLORS.get(pol), edgecolor="white", linewidth=1.0, zorder=3)
    ax.axvline(100, color=vs.INK2, lw=0.8, ls="--")
    # separators between groups
    groups = res.drop_duplicates("scenario")["group"].tolist()
    for i in range(1, len(groups)):
        if groups[i] != groups[i - 1]:
            ax.axhline(i - 0.5, color=vs.GRID, lw=1)
    ax.set_yticks(range(len(scen)), scen)
    ax.invert_yaxis()
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Total cost, indexed to (s, S) = 100 (lower is better)")
    ax.set_title("Stress tests on the test period (policies frozen, not re-tuned)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.4, -0.32 if len(scen) > 6 else -0.5))
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()

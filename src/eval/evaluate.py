"""Head-to-head evaluation: classical baselines vs PPO on the val or test split.

Writes (the prefix is --out-prefix, or the split name if that is not given):
  results/{prefix}_kpis_raw.csv      one row per (policy, model seed, lead-time seed)
  results/{prefix}_summary.csv       mean and 95% CI per policy
  figures/{prefix}_cost_breakdown.png, {prefix}_bullwhip.png, {prefix}_trajectories.png

Usage:  python -m src.eval.evaluate --split test --tags abl_oul robust marl --extra-baseline-tags robust
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from src import viz_style as vs
from src.baselines.tune_baselines import build_policies
from src.eval.metrics import evaluate, run_episode
from src.rl.policies import RLPolicy
from src.utils import FIGURES, MODELS, RESULTS, get_splits, load_config, make_env, sku_dirs

KPI_COLS = ["total_cost", "holding_cost", "backlog_cost", "order_cost", "fill_rate",
            "bullwhip_Retailer", "bullwhip_Warehouse", "bullwhip_Factory",
            "bullwhip_weekly_Retailer", "bullwhip_weekly_Warehouse", "bullwhip_weekly_Factory",
            "avg_on_hand_Retailer", "avg_on_hand_Warehouse", "avg_on_hand_Factory"]


DISPLAY = {"main": "PPO ((s,S) action)", "abl_oul": "PPO (order-up-to action)",
           "abl_qty": "PPO (raw-quantity action)", "abl_bw": "PPO + bullwhip penalty", "robust": "PPO-robust",
           "marl": "MARL (decentralized)", "marl_comm": "MARL + comm (lr 3e-4)",
           "marl_lr": "MARL (lr decay)", "marl_comm_lr": "MARL + comm (lr decay)", "marl_comm_s16": "MARL + comm (lr decay, msg 16)",
           "team_anh": "PPO (raw quantity)"}
COMM_LABEL = "MARL + attention comm"   # the communication variant picked on validation


def env_kwargs_for(args: dict) -> dict:
    """Environment settings a trained model expects, read from its saved training args."""
    return {"action_mode": args["action_mode"], "obs_lead_time": args.get("obs_lead_time", False),
            "obs_mode": "local" if args.get("marl") else "global"}


def _dirs(sku: str | None = None):
    """(results, models) folders: the active product's, or those of `sku` (used by the demo app)."""
    return (RESULTS, MODELS) if sku is None else sku_dirs(sku)[:2]


def selected_main_tag(sku: str | None = None) -> str:
    """Design picked on validation by src.eval.select_model (defaults to 'main')."""
    f = _dirs(sku)[0] / "selected_model.json"
    return json.loads(f.read_text())["main_tag"] if f.exists() else "main"


def selected_comm_tag(sku: str | None = None) -> str:
    """Communication variant picked on validation by src.eval.select_comm (defaults to 'marl_comm')."""
    f = _dirs(sku)[0] / "selected_comm.json"
    return json.loads(f.read_text())["comm_tag"] if f.exists() else "marl_comm"


def ppo_label(tag: str, sku: str | None = None) -> str:
    if tag == selected_main_tag(sku):
        return "PPO (RL)"
    if tag == selected_comm_tag(sku) and (_dirs(sku)[0] / "selected_comm.json").exists():
        return COMM_LABEL
    return DISPLAY.get(tag, f"PPO-{tag}")


def load_ppo_models(tags, sku: str | None = None) -> list[tuple[str, PPO, dict, str]]:
    """All trained seeds for each tag: (dir name, model, training args, display label)."""
    out = []
    for tag in ([tags] if isinstance(tags, str) else tags):
        if tag == "@comm":                     # placeholder: communication variant picked on validation
            tag = selected_comm_tag(sku)
        elif tag == "@main":                   # placeholder: main single-agent design picked on validation
            tag = selected_main_tag(sku)
        for d in sorted(_dirs(sku)[1].glob(f"ppo_{tag}_seed*")):
            if (d / "best_model.zip").exists():
                args = json.loads((d / "args.json").read_text())
                out.append((d.name, PPO.load(d / "best_model.zip", device="cpu", custom_objects=INFERENCE_ONLY),
                            args, ppo_label(tag, sku)))
    return out


# The training schedules are saved as pickled Python functions, which crash when loaded under another
# Python version (for example on a hosting server). Evaluation never uses them, so replace them on load.
INFERENCE_ONLY = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}


def all_baselines(baseline_tag: str = "default", extra_tags=(), sku: str | None = None) -> list:
    """Default-tuned baselines, plus an (s, S) re-tuned under each extra tag (e.g. 'robust')."""
    res = _dirs(sku)[0]
    pols = build_policies(json.loads((res / f"baseline_params_{baseline_tag}.json").read_text()))
    for tag in extra_tags:
        ss = build_policies(json.loads((res / f"baseline_params_{tag}.json").read_text()))[-1]
        ss.name = f"(s, S)-{tag}"
        pols.append(ss)
    return pols


def ci95(x: pd.Series) -> float:
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def timing_us(env, policy, n=2000) -> float:
    obs, _ = env.reset(seed=0)
    t = time.perf_counter()
    for _ in range(n):
        policy.act(env, obs) if getattr(policy, "uses_obs", False) else policy.act(env)
    return (time.perf_counter() - t) / n * 1e6


def run(cfg: dict, split: str, tags=("main",), baseline_tag: str = "default", extra_baseline_tags=(),
        splits: dict | None = None, out_prefix: str | None = None, make_figures: bool = True,
        verbose: bool = True) -> pd.DataFrame:
    splits = splits or get_splits(cfg)
    prefix = out_prefix or split
    seeds = list(range(cfg["eval"]["n_seeds"]))

    frames, timings, trajectories = [], {}, {}
    baselines = all_baselines(baseline_tag, extra_baseline_tags)
    for pol in baselines:
        env_fn = lambda: make_env(cfg, split, splits)
        frames.append(evaluate(env_fn, pol, seeds))
        timings[pol.name] = timing_us(env_fn(), pol)
        trajectories[pol.name] = run_episode(env_fn(), pol, seed=0)
    for name, model, args, label in load_ppo_models(tags):
        env_fn = lambda a=args: make_env(cfg, split, splits, **env_kwargs_for(a))
        pol = RLPolicy(model, name=label)
        df = evaluate(env_fn, pol, seeds)
        df["model"] = name
        frames.append(df)
        timings.setdefault(pol.name, timing_us(env_fn(), pol))
        trajectories.setdefault(pol.name, run_episode(env_fn(), pol, seed=0))

    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(RESULTS / f"{prefix}_kpis_raw.csv", index=False)

    g = raw.groupby("policy", sort=False)
    summary = g[KPI_COLS].mean()
    summary.insert(1, "total_cost_ci95", g["total_cost"].apply(ci95))
    summary["decision_time_us"] = pd.Series(timings)
    # "best baseline" = cheapest classical policy (never a learned one, e.g. PPO or MARL)
    best_base = summary.loc[[p.name for p in baselines], "total_cost"].idxmin()
    summary["cost_vs_best_baseline_%"] = 100 * (summary["total_cost"] / summary.loc[best_base, "total_cost"] - 1)
    summary.to_csv(RESULTS / f"{prefix}_summary.csv")
    if verbose:
        show = ["total_cost", "total_cost_ci95", "cost_vs_best_baseline_%", "fill_rate",
                "bullwhip_weekly_Retailer", "bullwhip_weekly_Warehouse", "bullwhip_weekly_Factory",
                "bullwhip_Factory", "decision_time_us"]
        print(f"\n=== {prefix.upper()} (best baseline: {best_base}) ===")
        print(summary[show].round(3).to_string())
        if "model" in raw:
            print("\nPPO per training seed:")
            print(raw.dropna(subset=["model"]).groupby("model")["total_cost"].mean().round(0).to_string())

    if make_figures:
        plot_cost_breakdown(summary, FIGURES / f"{prefix}_cost_breakdown.png")
        plot_bullwhip(summary, FIGURES / f"{prefix}_bullwhip.png")
        plot_trajectories(trajectories, FIGURES / f"{prefix}_trajectories.png",
                          compare=[best_base, "PPO (RL)"])
    return summary


def plot_cost_breakdown(summary: pd.DataFrame, path: Path):
    vs.apply()
    s = summary.sort_values("total_cost", ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(s) + 1.0))
    left = np.zeros(len(s))
    parts = [("holding_cost", "Holding", vs.SERIES[0]), ("backlog_cost", "Backlog / stock-out", vs.SERIES[1]),
             ("order_cost", "Fixed ordering", vs.SERIES[2])]
    for col, label, color in parts:
        vals = s[col].to_numpy() / 1e3
        ax.barh(s.index, vals, left=left, color=color, label=label, height=0.6,
                edgecolor="white", linewidth=1.5)
        left += vals
    for i, (tot, ci) in enumerate(zip(s["total_cost"] / 1e3, s["total_cost_ci95"] / 1e3)):
        ax.text(tot + left.max() * 0.01, i, f"{tot:,.0f}k ± {ci:,.1f}k", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.2)
    ax.set_xlabel("Total supply-chain cost over the period (thousands)")
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_title("Total cost by component (mean over lead-time seeds, 95% CI)")
    ax.legend(loc="lower right", ncol=3, bbox_to_anchor=(1, -0.45 if len(s) < 4 else -0.3))
    fig.savefig(path)
    plt.close(fig)


def plot_bullwhip(summary: pd.DataFrame, path: Path):
    vs.apply()
    stages = ["Retailer", "Warehouse", "Factory"]
    pols = list(summary.index)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    w = 0.8 / len(pols)
    x = np.arange(len(stages))
    for ax, key, title in ((axes[0], "bullwhip_weekly_", "Weekly order totals"),
                           (axes[1], "bullwhip_", "Daily orders (includes batching)")):
        for j, p in enumerate(pols):
            vals = [summary.loc[p, f"{key}{st}"] for st in stages]
            ax.bar(x + (j - (len(pols) - 1) / 2) * w, vals, width=w * 0.92, label=p,
                   color=vs.POLICY_COLORS.get(p, vs.SERIES[5]), hatch=vs.POLICY_HATCH.get(p, ""),
                   edgecolor="white", linewidth=0)
        ax.axhline(1, color=vs.INK2, lw=0.8, ls="--", label="No amplification (= 1)")
        ax.set_yscale("log")
        ax.set_xticks(x, stages)
        ax.set_title(title)
    axes[0].set_ylabel("Var(orders) / Var(demand), log")
    fig.suptitle("Bullwhip ratio by echelon", x=0.01, ha="left", fontweight="bold", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path)
    plt.close(fig)


def plot_trajectories(traj: dict, path: Path, compare: list[str], days: int = 90):
    vs.apply()
    compare = [c for c in compare if c in traj]
    stages = ["Retailer", "Warehouse", "Factory"]
    fig, axes = plt.subplots(len(stages), 2, figsize=(7.2, 5.4), sharex=True)
    for i, st in enumerate(stages):
        for p in compare:
            h = traj[p]
            c = vs.POLICY_COLORS.get(p, vs.SERIES[5])
            axes[i, 0].plot(h["on_hand"][:days, i], color=c, label=p, lw=1.3)
            axes[i, 1].plot(h["orders"][:days, i], color=c, label=p, lw=1.1)
        if i == 0:
            d = traj[compare[0]]["demand"][:days]
            axes[i, 1].plot(d, color="#9c9c9c", lw=1.0, ls=":", label="Customer demand")
        axes[i, 0].set_ylabel(st)
    axes[0, 0].set_title("On-hand inventory (units)")
    axes[0, 1].set_title("Orders placed (units / day)")
    for ax in axes[-1]:
        ax.set_xlabel("Day of evaluation period")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--tags", nargs="+", default=None,
                    help="PPO model tags (default: the validation-selected main design + robust)")
    ap.add_argument("--baseline-tag", default="default")
    ap.add_argument("--extra-baseline-tags", nargs="*", default=[], help="e.g. robust")
    ap.add_argument("--out-prefix", default=None)
    args = ap.parse_args()
    tags = args.tags or [selected_main_tag(), "robust"]
    run(load_config(args.config), args.split, tags, args.baseline_tag, args.extra_baseline_tags,
        out_prefix=args.out_prefix)


if __name__ == "__main__":
    main()

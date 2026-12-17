"""Attention weights of the communicating multi-agent policy (variant A): which tier listens to which.

Each tier's agent spreads 100% of its attention over the messages of the other two tiers.
We average the weights over every day of the period, over lead-time seeds and over the
three training seeds, under normal conditions and under 15% supply disruptions.

Writes results/{prefix}_attention.csv and figures/{prefix}_attention.png.

Usage:  python -m src.eval.attention_map --split test --prefix test
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import viz_style as vs
from src.eval.evaluate import env_kwargs_for, load_ppo_models, selected_comm_tag
from src.eval.metrics import run_episode
from src.rl.policies import RLPolicy
from src.utils import FIGURES, RESULTS, get_splits, load_config, make_env, override

STAGES = ["Retailer", "Warehouse", "Factory"]


class AttnRecorder(RLPolicy):
    """RL policy that also stores the attention matrix used for every decision."""

    def __init__(self, model, name):
        super().__init__(model, name=name)
        self.mats = []

    def act(self, env, obs):
        out = super().act(env, obs)
        self.mats.append(self.model.policy.mlp_extractor.last_attn[0].cpu().numpy())
        return out


def mean_attention(cfg, split, splits, models, seeds) -> tuple[np.ndarray, np.ndarray]:
    """Mean attention matrix, and its day-to-day standard deviation (how much attention moves)."""
    means, stds = [], []
    for _, model, a, label in models:
        rec = AttnRecorder(model, label)
        for s in seeds:
            run_episode(make_env(cfg, split, splits, **env_kwargs_for(a)), rec, seed=s)
        means.append(np.mean(rec.mats, axis=0))
        stds.append(np.std(rec.mats, axis=0))
    return np.mean(means, axis=0), np.mean(stds, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--prefix", default=None, help="default: the split name")
    ap.add_argument("--tag", default=None, help="default: the communication variant picked on validation")
    ap.add_argument("--n-seeds", type=int, default=10)
    args = ap.parse_args()
    prefix = args.prefix or args.split

    cfg = load_config()
    splits = get_splits(cfg)
    models = load_ppo_models([args.tag or selected_comm_tag()])
    seeds = list(range(args.n_seeds))
    conds = {"Normal operation": cfg,
             "15% supply disruptions": override(cfg, **{"env.disruption.prob": 0.15})}
    res = {k: mean_attention(c, args.split, splits, models, seeds) for k, c in conds.items()}
    mats = {k: v[0] for k, v in res.items()}

    rows = [{"condition": k, "listener": STAGES[i], "sender": STAGES[j], "weight": m[i, j],
             "weight_daily_std": res[k][1][i, j]}
            for k, m in mats.items() for i in range(3) for j in range(3) if i != j]
    pd.DataFrame(rows).to_csv(RESULTS / f"{prefix}_attention.csv", index=False)
    for k, m in mats.items():
        print(f"\n{k}  (row = listener, column = sender)")
        print(pd.DataFrame(m, index=STAGES, columns=STAGES).round(3).to_string())
        print("day-to-day std:\n" + pd.DataFrame(res[k][1], index=STAGES, columns=STAGES).round(3).to_string())

    vs.apply()
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", vs.SERIES[0]])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, (k, m) in zip(axes, mats.items()):
        shown = np.ma.masked_where(np.eye(3, dtype=bool), m)
        ax.imshow(shown, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                if i == j:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=vs.GRID))
                    ax.text(j, i, "self\n(blocked)", ha="center", va="center", fontsize=7, color=vs.INK2)
                else:
                    ax.text(j, i, f"{100 * m[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                            color="white" if m[i, j] > 0.6 else vs.INK)
        ax.set_xticks(range(3), STAGES)
        ax.set_yticks(range(3), STAGES)
        ax.grid(False)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("listens to (message sender)")
        ax.set_title(k)
    axes[0].set_ylabel("agent (listener)")
    fig.suptitle("Where each tier's agent puts its attention", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.text(0.01, -0.02, "Each agent splits 100% of its attention over the two other tiers; 50% / 50% = no preference. "
             "Averaged over all days, lead-time seeds and training seeds.", fontsize=7.5, color=vs.INK2)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_attention.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

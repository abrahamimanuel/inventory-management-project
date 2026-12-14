"""Cross-product figures for the report (all three study products side by side).

figures/report_cost_index.png
    Test cost of each policy per product, indexed to that product's best classical baseline
    (= 100). Lower is better. Error bars are 95% intervals over the 30 lead-time draws.
figures/report_training_curves.png
    Validation cost while training, one panel per product, mean over 3 training seeds with the
    seed range shaded, indexed to the tuned (s, S) policy on the same validation period (= 100).
    Each panel has its own y scale; values above 135 run off the top, unaltered.
    The training callback scores each checkpoint on 5 lead-time draws (the final tables use 30).

Reads results/<SKU>/test_comm_summary.csv, results/<SKU>/test_summary.csv,
results/<SKU>/val_control_summary.csv, results/<SKU>/selected_*.json and
models/<SKU>/ppo_<tag>_seed*/val_curve.csv. Writes into the top-level figures/ folder and
results/report_cross_product.csv (the numbers behind the figures).

Usage:  python -m src.eval.report_figure
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import viz_style as vs
from src.eval.evaluate import selected_comm_tag, selected_main_tag
from src.utils import ROOT, load_config, sku_dirs, sku_list

BASELINES = ["Base-stock", "(s, Q)", "(s, S)"]
POLICIES = [  # (row in the summary tables, legend label)
    ("Base-stock", "Base-stock"),
    ("(s, Q)", "(s, Q)"),
    ("(s, S)", "(s, S)"),
    ("PPO (RL)", "PPO (single agent)"),
    ("MARL (decentralized)", "MARL (local info)"),
    ("MARL + attention comm", "MARL + comm."),
]


def product_label(sku: str) -> str:
    d = load_config(sku=sku)["data"]
    return f"{sku}\n{d['item_id']}\n({d['pattern']})"


def test_table(sku: str) -> pd.DataFrame:
    res = sku_dirs(sku)[0]
    t = pd.read_csv(res / "test_summary.csv").set_index("policy")
    comm = pd.read_csv(res / "test_comm_summary.csv").set_index("policy")
    return pd.concat([t, comm.loc[["MARL + attention comm"]]])


def seed_curves(sku: str, tag: str) -> pd.DataFrame:
    models = sku_dirs(sku)[1]
    frames = [pd.read_csv(p).set_index("timesteps")["val_cost"].rename(p.parent.name)
              for p in sorted(models.glob(f"ppo_{tag}_seed*/val_curve.csv"))]
    return pd.concat(frames, axis=1)


def cost_index(skus: list[str]) -> pd.DataFrame:
    rows = []
    for sku in skus:
        t = test_table(sku)
        best = t.loc[BASELINES, "total_cost"].idxmin()
        ref = t.loc[best, "total_cost"]
        for pol, label in POLICIES:
            rows.append({"sku": sku, "policy": pol, "label": label, "best_baseline": best,
                         "total_cost": t.loc[pol, "total_cost"],
                         "index": 100 * t.loc[pol, "total_cost"] / ref,
                         "ci_index": 100 * t.loc[pol, "total_cost_ci95"] / ref,
                         "fill_rate": t.loc[pol, "fill_rate"],
                         "bullwhip_weekly_Factory": t.loc[pol, "bullwhip_weekly_Factory"],
                         "main_tag": selected_main_tag(sku), "comm_tag": selected_comm_tag(sku)})
    return pd.DataFrame(rows)


def plot_cost_index(df: pd.DataFrame, skus: list[str]):
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    n = len(POLICIES)
    w = 0.13
    xs = np.arange(len(skus))
    for k, (pol, label) in enumerate(POLICIES):
        d = df[df.policy == pol].set_index("sku").loc[skus]
        x = xs + (k - (n - 1) / 2) * w
        ax.bar(x, d["index"], width=w * 0.88, color=vs.POLICY_COLORS[pol], label=label,
               hatch=vs.POLICY_HATCH.get(pol, ""), edgecolor="white", linewidth=0)
        ax.errorbar(x, d["index"], yerr=d["ci_index"], fmt="none", ecolor=vs.INK2, elinewidth=0.7, capsize=0)
        if pol == "PPO (RL)":  # direct label on the headline policy only
            for xi, v in zip(x, d["index"]):
                ax.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=vs.INK)
    ax.axhline(100, color=vs.INK2, ls="--", lw=0.8)
    ax.set_xticks(xs, [product_label(s) for s in skus], fontsize=7.5)
    ax.set_ylabel("Test cost (best baseline = 100)")
    ax.set_ylim(0, 150)
    ax.set_title("Test cost by product, indexed to the best classical baseline (lower is better)")
    ax.legend(loc="upper center", fontsize=7, ncol=6, handlelength=1.4, columnspacing=0.9,
              bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(ROOT / "figures/report_cost_index.png")
    plt.close(fig)


def plot_training_curves(skus: list[str]):
    fig, axes = plt.subplots(1, len(skus), figsize=(7.4, 2.2))
    for ax, sku in zip(axes, skus):
        res = sku_dirs(sku)[0]
        sS = pd.read_csv(res / "val_control_summary.csv").set_index("policy").loc["(s, S)", "total_cost"]
        curves = [(selected_main_tag(sku), "PPO (single agent)", "PPO (RL)", "-"),
                  ("marl", "MARL (local info)", "MARL (decentralized)", "-"),
                  (selected_comm_tag(sku), "MARL + comm.", "MARL + attention comm", "--")]
        lo, hi = 100.0, 100.0
        for tag, label, key, ls in curves:
            c = 100 * seed_curves(sku, tag) / sS
            lo, hi = min(lo, c.min().min()), max(hi, c.mean(axis=1).max())
            x = c.index / 1e6
            col = vs.POLICY_COLORS[key]
            ax.fill_between(x, c.min(axis=1), c.max(axis=1), color=col, alpha=0.15, linewidth=0)
            ax.plot(x, c.mean(axis=1), color=col, ls=ls, label=label)
        ax.axhline(100, color=vs.POLICY_COLORS["(s, S)"], ls=":", lw=1.6, label="Tuned (s, S)")
        d = load_config(sku=sku)["data"]
        ax.set_title(f"{sku} ({d['pattern']})", fontsize=9)
        ax.set_xlim(0, 2.0)
        ax.set_ylim(np.floor(lo / 10) * 10 - 5, min(hi, 130) + 5)  # the panels have their own scales
        ax.set_xlabel("Training steps (millions)")
    axes[0].set_ylabel("Validation cost\n((s, S) = 100)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(ROOT / "figures/report_training_curves.png")
    plt.close(fig)


def main():
    vs.apply()
    skus = sku_list()
    df = cost_index(skus)
    df.to_csv(ROOT / "results/report_cross_product.csv", index=False)
    plot_cost_index(df, skus)
    plot_training_curves(skus)
    print(df.pivot(index="label", columns="sku", values="index").round(1).to_string())
    print("wrote figures/report_cost_index.png, figures/report_training_curves.png, "
          "results/report_cross_product.csv")


if __name__ == "__main__":
    main()

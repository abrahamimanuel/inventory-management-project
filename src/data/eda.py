"""Exploratory data analysis for Chapter 2: the three study products side by side.

Product choice and every statistic that could steer a design decision use the training
(calibration) period only. The time-series plot shows all periods so readers can see the
time-based split.

Writes
  figures/eda_adi_cv2.png        demand classes of every product at store CA_3, study products marked
  figures/eda_timeseries.png     daily demand of each product, periods shaded, suspected stock-outs marked
  figures/eda_panel.png          weekday pattern, autocorrelation, level per period, calendar effects
  results/eda_split_stats.csv    mean, variability, zero share and longest zero run per product and period
  results/eda_stockout_gaps.csv  runs of zero sales too long to be chance (sales are censored by stock-outs)

Usage:  python -m src.data.eda
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import viz_style as vs
from src.utils import ROOT, load_config, sku_list
from src.data.m5_loader import load_dataset_series

ADI_CUT, CV2_CUT = 1.32, 0.49          # Syntetos and Boylan class boundaries
SPLIT_NAME = {"train": "Calibration", "val": "Validation", "test": "Test"}


def zero_runs(x: np.ndarray) -> list[tuple[int, int]]:
    """(start index, length) of every run of zero sales."""
    runs, start = [], None
    for i, v in enumerate(list(x) + [1]):
        if v == 0 and start is None:
            start = i
        elif v != 0 and start is not None:
            runs.append((start, i - start))
            start = None
    return runs


def chance_limit(train: np.ndarray, alpha: float = 0.01) -> float:
    """Longest zero run that chance explains: with daily zero probability p0 (train period),
    a run of L zeros starts on a given day with probability p0^L; over n days the expected
    number of such runs is below alpha once L > log(alpha / n) / log(p0)."""
    p0 = min(max((train == 0).mean(), 1e-3), 0.999)
    return float(np.log(alpha / len(train)) / np.log(p0))


def main():
    cfg0 = load_config()
    vs.apply()
    figs, res = ROOT / "figures", ROOT / "results"
    figs.mkdir(exist_ok=True), res.mkdir(exist_ok=True)
    skus = sku_list(cfg0)

    data, rows, gaps = {}, [], []
    for sku in skus:
        cfg = load_config(sku=sku)
        d = cfg["data"]
        df = load_dataset_series(d["dataset_file"], d["item_id"], d["store_id"], d["m5_dir"])
        parts = {k: df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True)
                 for k, (a, b) in d["splits"].items()}
        lim = chance_limit(parts["train"]["demand"].to_numpy())
        data[sku] = (cfg, df, parts, lim)
        for name, p in parts.items():
            x = p["demand"].to_numpy(dtype=float)
            runs = zero_runs(x)
            rows.append({"sku": sku, "item_id": d["item_id"], "pattern": d["pattern"], "split": name,
                         "start": p["date"].min().date(), "end": p["date"].max().date(), "days": len(x),
                         "mean": x.mean(), "std": x.std(ddof=1), "cv": x.std(ddof=1) / x.mean(),
                         "var_to_mean": x.var(ddof=1) / x.mean(), "zero_share": (x == 0).mean(),
                         "longest_zero_run": max((L for _, L in runs), default=0),
                         "p95": np.percentile(x, 95), "max": x.max()})
        for s, L in zero_runs(df["demand"].to_numpy()):
            if L > lim:
                gaps.append({"sku": sku, "item_id": d["item_id"], "start": df["date"][s].date(),
                             "end": df["date"][s + L - 1].date(), "days": L, "chance_limit_days": round(lim, 1)})

    st = pd.DataFrame(rows)
    st.to_csv(res / "eda_split_stats.csv", index=False)
    pd.DataFrame(gaps).to_csv(res / "eda_stockout_gaps.csv", index=False)
    print(st.round(3).to_string(index=False))
    print(f"\n{len(gaps)} zero-sales runs longer than chance explains (results/eda_stockout_gaps.csv)")

    plot_adi_cv2(skus, data, figs / "eda_adi_cv2.png")
    plot_timeseries(skus, data, figs / "eda_timeseries.png")
    plot_panel(skus, data, st, figs / "eda_panel.png")
    print(f"figures written to {figs}")


def plot_adi_cv2(skus, data, path):
    """Every product of the store in the ADI / CV2 plane (train period, from new_dataset)."""
    a = pd.read_csv(ROOT / "new_dataset/adi_cv2_all_skus.csv").dropna(subset=["ADI", "CV2"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for pat, g in a.groupby("Demand_Pattern"):
        ax.scatter(g["ADI"], g["CV2"], s=6, color=vs.PATTERN_COLORS.get(pat, vs.INK2), alpha=0.35, lw=0,
                   label=f"{pat} ({len(g):,})")
    ax.axvline(ADI_CUT, color=vs.INK2, lw=0.8, ls="--")
    ax.axhline(CV2_CUT, color=vs.INK2, lw=0.8, ls="--")
    for sku in skus:
        cfg = data[sku][0]
        r = a[(a["item_id"] == cfg["data"]["item_id"]) & (a["store_id"] == cfg["data"]["store_id"])].iloc[0]
        ax.scatter(r["ADI"], r["CV2"], s=70, color=vs.SKU_COLORS[sku], edgecolor="white", lw=1.5, zorder=5)
        off = {"SKU_1": (-4, -22), "SKU_2": (8, 6), "SKU_3": (10, -3)}.get(sku, (8, 4))
        ax.annotate(f"{sku}  {r['item_id']}", (r["ADI"], r["CV2"]), xytext=off, textcoords="offset points",
                    fontsize=7.5, color=vs.INK, fontweight="bold", ha="left", va="center" if sku == "SKU_3" else "baseline")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("ADI: average days between sales (log scale)")
    ax.set_ylabel("CV² of non-zero sales (log)")
    ax.set_title("Demand classes of the 2,932 products sold at store CA_3 (calibration period)")
    for x, y, t, ha in ((1.26, 4.5, "Erratic", "right"), (1.4, 4.5, "Lumpy", "left"),
                        (1.26, 0.02, "Smooth", "right"), (1.4, 0.02, "Intermittent", "left")):
        ax.text(x, y, t, fontsize=8, color=vs.INK2, fontstyle="italic", ha=ha)
    ax.grid(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), markerscale=2.5, title="Class (products)",
              title_fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_timeseries(skus, data, path):
    fig, axes = plt.subplots(len(skus), 1, figsize=(7.2, 1.85 * len(skus)), sharex=True)
    for k, (ax, sku) in enumerate(zip(np.atleast_1d(axes), skus)):
        cfg, df, parts, lim = data[sku]
        col = vs.SKU_COLORS[sku]
        for name, p in parts.items():
            ax.axvspan(p["date"].min(), p["date"].max(), color=vs.SPLIT_SHADE[name], lw=0, zorder=0)
            if k == 0:
                ax.text(p["date"].min() + (p["date"].max() - p["date"].min()) / 2, 1.0,
                        f"{SPLIT_NAME[name]}\n{p['date'].min():%b '%y} to {p['date'].max():%b '%y}",
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color=vs.INK2)
        first = True
        for s, L in zero_runs(df["demand"].to_numpy()):
            if L > lim:
                ax.axvspan(df["date"][s], df["date"][s + L - 1], color=vs.SERIES[7], alpha=0.25, lw=0, zorder=1,
                           label="Zero-sales run too long for chance" if first else None)
                first = False
        ax.plot(df["date"], df["demand"], color=col, alpha=0.35, lw=0.5)
        ax.plot(df["date"], df["demand"].rolling(28, center=True).mean(), color=col, lw=1.6)
        mu = parts["train"]["demand"].mean()
        ax.set_title(f"{sku}  {cfg['data']['item_id']} ({cfg['data']['pattern']}), "
                     f"calibration mean {mu:.1f} units/day", fontsize=9, pad=3 if k else 26)
        ax.set_ylabel("Units / day")
        ax.set_ylim(0, df["demand"].quantile(0.995) * 1.15)
        if not first:
            ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def plot_panel(skus, data, st, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    names = ["Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri"]           # M5 wday 1 = Saturday

    ax = axes[0, 0]
    for sku in skus:
        tr = data[sku][2]["train"]
        wk = tr.groupby("dow")["demand"].mean()
        ax.plot(names, wk / tr["demand"].mean(), marker="o", ms=3.5, color=vs.SKU_COLORS[sku], label=sku)
    ax.axhline(1, color=vs.INK2, lw=0.8, ls="--")
    ax.set_title("Weekly pattern (index, mean = 1)")
    ax.legend(loc="upper right", ncol=3)

    ax = axes[0, 1]
    lags = np.arange(1, 29)
    for sku in skus:
        x = pd.Series(data[sku][2]["train"]["demand"].to_numpy(dtype=float))
        ax.plot(lags, [x.autocorr(l) for l in lags], marker="o", ms=2.5, lw=1.2, color=vs.SKU_COLORS[sku])
    ax.axhline(0, color=vs.INK2, lw=0.8)
    for l in (7, 14, 21, 28):
        ax.axvline(l, color=vs.GRID, lw=0.8, zorder=0)
    ax.set_title("Autocorrelation (calibration)")
    ax.set_xlabel("Lag (days)")

    ax = axes[1, 0]
    w = 0.26
    order = ["train", "val", "test"]
    for i, sku in enumerate(skus):
        g = st[st["sku"] == sku].set_index("split")
        idx = g.loc[order, "mean"] / g.loc["train", "mean"] * 100
        bars = ax.bar(np.arange(3) + (i - 1) * w, idx, width=w * 0.92, color=vs.SKU_COLORS[sku], label=sku)
        for b, v in zip(bars, idx):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", fontsize=6.5, color=vs.INK2)
    ax.set_xticks(range(3), [SPLIT_NAME[s] for s in order])
    ax.set_ylim(0, 125)
    ax.set_title("Demand level by period (calibration = 100)")

    ax = axes[1, 1]
    for i, sku in enumerate(skus):
        tr = data[sku][2]["train"]
        base = tr[(tr["is_event"] == 0) & (tr["snap"] == 0)]["demand"].mean()
        vals = [tr[tr["snap"] == 1]["demand"].mean() / base * 100, tr[tr["is_event"] == 1]["demand"].mean() / base * 100]
        ax.bar(np.arange(2) + (i - 1) * w, vals, width=w * 0.92, color=vs.SKU_COLORS[sku])
    ax.axhline(100, color=vs.INK2, lw=0.8, ls="--")
    ax.set_xticks(range(2), ["SNAP day", "Event day"])
    ax.set_title("Calendar effects (normal day = 100)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()

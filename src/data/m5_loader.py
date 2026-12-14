"""M5 (Walmart) demand loader.

Turns the wide M5 sales table into a single daily demand series for one
item at one store, with calendar features, and splits it by date (no shuffling,
so there is no look-ahead leakage).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _paths(m5_dir: str | Path):
    """Paths of the two raw files; downloads the M5 data first if either is missing."""
    m5_dir = ROOT / m5_dir if not Path(m5_dir).is_absolute() else Path(m5_dir)
    sales, cal = m5_dir / "sales_train_evaluation.csv", m5_dir / "calendar.csv"
    if not (sales.exists() and cal.exists()):
        from src.data.download import ensure_m5
        ensure_m5(m5_dir)
    return sales, cal


def load_calendar(m5_dir: str | Path = "data/raw/m5") -> pd.DataFrame:
    _, cal_path = _paths(m5_dir)
    cal = pd.read_csv(cal_path, parse_dates=["date"])
    cal["is_event"] = cal["event_name_1"].notna().astype(int)
    return cal


def load_sales_wide(m5_dir: str | Path = "data/raw/m5") -> pd.DataFrame:
    sales_path, _ = _paths(m5_dir)
    return pd.read_csv(sales_path)


def rank_candidates(sales: pd.DataFrame, cal: pd.DataFrame, top: int = 20,
                    train_end: str = "2014-06-30") -> pd.DataFrame:
    """Rank item-store series by suitability for an inventory study.

    Statistics use only the training window so the choice cannot leak test info.
    We want high volume (so integer effects are small), few zero-demand days
    (zeros in M5 are often stock-outs rather than true zero demand), and
    moderate variability.
    """
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    train_days = cal.loc[cal["date"] <= train_end, "d"].tolist()
    train_cols = [c for c in day_cols if c in set(train_days)]
    X = sales[train_cols].to_numpy(dtype=float)
    # ignore the leading zeros before an item was first sold
    first_sale = np.argmax(X > 0, axis=1)
    stats = []
    for i, fs in enumerate(first_sale):
        x = X[i, fs:]
        if len(x) < 365:
            continue
        stats.append((i, x.mean(), x.std() / max(x.mean(), 1e-9), (x == 0).mean(), len(x)))
    s = pd.DataFrame(stats, columns=["row", "mean", "cv", "zero_share", "n_days"])
    s = s[s["zero_share"] < 0.02].sort_values("mean", ascending=False).head(top)
    meta = sales.loc[s["row"], ["item_id", "dept_id", "cat_id", "store_id"]].reset_index(drop=True)
    return pd.concat([meta, s.drop(columns="row").reset_index(drop=True)], axis=1)


def load_series(item_id: str, store_id: str, m5_dir: str | Path = "data/raw/m5",
                cache_dir: str | Path = "data/processed") -> pd.DataFrame:
    """Return a daily DataFrame: date, demand, dow, month, is_event, snap.

    Cached to ``data/processed`` because parsing the full M5 file is slow.
    """
    cache = ROOT / cache_dir / f"{item_id}_{store_id}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])

    sales = load_sales_wide(m5_dir)
    row = sales[(sales["item_id"] == item_id) & (sales["store_id"] == store_id)]
    if row.empty:
        raise ValueError(f"{item_id} @ {store_id} not found in M5")
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    s = row[day_cols].T.reset_index()
    s.columns = ["d", "demand"]

    cal = load_calendar(m5_dir)
    state = store_id.split("_")[0]
    df = s.merge(cal[["d", "date", "wday", "month", "is_event", f"snap_{state}"]], on="d")
    df = df.rename(columns={f"snap_{state}": "snap", "wday": "dow"})
    df = df[["date", "demand", "dow", "month", "is_event", "snap"]]

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def load_dataset_series(dataset_file: str | Path, item_id: str, store_id: str,
                        m5_dir: str | Path = "data/raw/m5", cache_dir: str | Path = "data/processed") -> pd.DataFrame:
    """Same output as ``load_series``, but the demand comes from the prepared study file
    (new_dataset/final_filtered_dataset.csv: one row per product and day, column ``Demand``).
    Weekday, event and SNAP flags are joined from the M5 calendar. Cached to ``data/processed``,
    so the 48 MB M5 download is only needed the first time."""
    cache = ROOT / cache_dir / f"{item_id}_{store_id}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    path = ROOT / dataset_file if not Path(dataset_file).is_absolute() else Path(dataset_file)
    data = pd.read_csv(path, parse_dates=["date"])
    s = data[(data["item_id"] == item_id) & (data["store_id"] == store_id)].sort_values("date")
    if s.empty:
        raise ValueError(f"{item_id} @ {store_id} not found in {dataset_file}")
    if s["date"].duplicated().any() or (s["date"].diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError(f"{item_id} @ {store_id}: dates in {dataset_file} are not one row per consecutive day")
    cal = load_calendar(m5_dir)
    state = store_id.split("_")[0]
    df = s[["date", "Demand"]].rename(columns={"Demand": "demand"}).merge(
        cal[["date", "wday", "month", "is_event", f"snap_{state}"]], on="date", how="left")
    df = df.rename(columns={f"snap_{state}": "snap", "wday": "dow"})
    df = df[["date", "demand", "dow", "month", "is_event", "snap"]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def split_series(df: pd.DataFrame, splits: dict) -> dict[str, pd.DataFrame]:
    """Split by inclusive date ranges, e.g. {"train": ["2011-01-29", "2014-06-30"], ...}."""
    out = {}
    for name, (start, end) in splits.items():
        m = (df["date"] >= start) & (df["date"] <= end)
        out[name] = df.loc[m].reset_index(drop=True)
    return out

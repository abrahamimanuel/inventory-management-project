"""Config loading, output folders and environment factory shared by baselines, RL and evaluation.

The study has several products (configs/default.yaml, data.skus). One of them is active per
process: the INV_SKU environment variable if set (src.run_all --sku sets it for every job),
otherwise data.sku in the config. Every script reads and writes the active product's folders:
    results/<SKU>/   models/<SKU>/   figures/<SKU>/
Cross-product outputs (EDA overview, report figures) go to results/ and figures/ directly.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import yaml

from src.data.m5_loader import load_dataset_series, load_series, split_series
from src.env.multi_echelon_env import MultiEchelonInvEnv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/default.yaml"


def _read_yaml(path: str | Path) -> dict:
    path = ROOT / path if not Path(path).is_absolute() else Path(path)
    with open(path) as f:
        return yaml.safe_load(f)


def sku_list(cfg: dict | None = None) -> list[str]:
    cfg = cfg or _read_yaml(DEFAULT_CONFIG)
    return list((cfg["data"].get("skus") or {}).keys())


def active_sku(cfg: dict | None = None) -> str | None:
    cfg = cfg or _read_yaml(DEFAULT_CONFIG)
    skus = cfg["data"].get("skus")
    if not skus:
        return None
    sku = os.environ.get("INV_SKU") or cfg["data"].get("sku") or next(iter(skus))
    if sku not in skus:
        raise ValueError(f"unknown SKU {sku!r}; choose from {', '.join(skus)}")
    return sku


def sku_dirs(sku: str | None) -> tuple[Path, Path, Path]:
    """(results, models, figures) folders of one product."""
    sub = Path(sku) if sku else Path()
    return ROOT / "results" / sub, ROOT / "models" / sub, ROOT / "figures" / sub


SKU = active_sku()
RESULTS, MODELS, FIGURES = sku_dirs(SKU)
for _d in (RESULTS, MODELS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path = DEFAULT_CONFIG, sku: str | None = None) -> dict:
    """Read the config and fill in the active product (or `sku`): item_id, store_id, and the
    next product in the list as the distribution-shift product."""
    cfg = _read_yaml(path)
    skus = cfg["data"].get("skus")
    if skus:
        sku = sku or active_sku(cfg)
        names = list(skus)
        nxt = names[(names.index(sku) + 1) % len(names)]
        cfg["data"].update(sku=sku, item_id=skus[sku]["item_id"], store_id=skus[sku]["store_id"],
                           pattern=skus[sku].get("pattern", ""),
                           shift_item_id=skus[nxt]["item_id"], shift_store_id=skus[nxt]["store_id"])
    return cfg


def override(cfg: dict, **changes) -> dict:
    """Return a deep copy of cfg with dotted-key overrides, e.g. override(cfg, **{"costs.backlog": [20, 3, 2]})."""
    cfg = copy.deepcopy(cfg)
    for key, val in changes.items():
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = val
    return cfg


def apply_sets(cfg: dict, sets: list[str] | None) -> dict:
    """CLI overrides: ["costs.backlog=[20,3,2]", "env.disruption.prob=0.1"] (values parsed as YAML)."""
    if not sets:
        return cfg
    return override(cfg, **{k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in sets)})


def get_splits(cfg: dict, item_id: str | None = None, store_id: str | None = None) -> dict:
    d = cfg["data"]
    if d["source"] == "poisson":
        rng = np.random.default_rng(cfg["seed"])
        out = {}
        for name, n in (("train", 1249), ("val", 365), ("test", 327)):
            out[name] = {"demand": rng.poisson(d["poisson_mean"], n), "dow": np.arange(n) % 7 + 1}
        return out
    item_id, store_id = item_id or d["item_id"], store_id or d["store_id"]
    if d["source"] == "new_dataset":
        df = load_dataset_series(d["dataset_file"], item_id, store_id, d["m5_dir"])
    else:
        df = load_series(item_id, store_id, d["m5_dir"])
    parts = split_series(df, d["splits"])
    return {k: {"demand": v["demand"].to_numpy(), "dow": v["dow"].to_numpy(), "date": v["date"].to_numpy(),
                "snap": v["snap"].to_numpy(), "is_event": v["is_event"].to_numpy()}
            for k, v in parts.items()}


def make_env(cfg: dict, split: str = "train", splits: dict | None = None, **kwargs) -> MultiEchelonInvEnv:
    """Train envs sample random 365-day windows; val/test envs replay the full period.

    Normalisation always uses the training-period mean demand so the val/test data cannot leak in.
    """
    splits = splits or get_splits(cfg)
    s = splits[split]
    mu = float(np.mean(splits["train"]["demand"]))
    if split == "train":
        defaults = dict(random_start=True, horizon=cfg["env"]["horizon"])
    else:
        defaults = dict(random_start=False, horizon=len(s["demand"]))
    defaults.update(kwargs)
    return MultiEchelonInvEnv(s["demand"], cfg, dow=s["dow"], demand_mean=mu, **defaults)

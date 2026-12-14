"""Operational KPIs computed from an episode history."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.env.multi_echelon_env import MultiEchelonInvEnv


def run_episode(env: MultiEchelonInvEnv, policy, seed: int, start: int | None = None,
                warmup: int = 0) -> dict[str, np.ndarray]:
    """Roll out ``policy`` (anything with ``act(env)``) for one episode and return its history.

    ``warmup`` days are simulated but excluded from KPIs, so the arbitrary initial
    inventory does not dominate short evaluation windows.
    """
    options = {"start": start} if start is not None else None
    obs, _ = env.reset(seed=seed, options=options)
    done = False
    uses_obs = getattr(policy, "uses_obs", False)
    while not done:
        if uses_obs:
            obs, _, _, done, _ = env.step_orders(policy.act(env, obs))
        else:
            _, done, _ = env.advance(policy.act(env))
    h = env.get_history()
    if warmup:
        h = {k: v[warmup:] for k, v in h.items()}
    return h


def kpis(h: dict[str, np.ndarray], stage_names=("Retailer", "Warehouse", "Factory")) -> dict:
    D = h["demand"].astype(float)
    q = h["orders"].astype(float)
    out = {
        "total_cost": h["cost"].sum(),
        "holding_cost": h["holding_cost"].sum(),
        "backlog_cost": h["backlog_cost"].sum(),
        "order_cost": h["order_cost"].sum(),
        "fill_rate": h["filled_new"].sum() / max(D.sum(), 1),
        "cost_per_day": h["cost"].mean(),
    }
    var_d = D.var()
    # weekly version: variance of 7-day order totals vs 7-day demand totals. Summing over
    # the week hides batching inside a week, so the ratio shows amplification from week to week
    n_w = len(D) // 7
    Dw = D[:n_w * 7].reshape(n_w, 7).sum(1)
    qw = q[:n_w * 7].reshape(n_w, 7, -1).sum(1)
    for i, name in enumerate(stage_names):
        out[f"bullwhip_{name}"] = q[:, i].var() / var_d if var_d > 0 else np.nan
        out[f"bullwhip_weekly_{name}"] = qw[:, i].var() / Dw.var() if Dw.var() > 0 else np.nan
        out[f"avg_on_hand_{name}"] = h["on_hand"][:, i].mean()
        out[f"orders_placed_{name}"] = int((q[:, i] > 0).sum())
    return out


def evaluate(env_fn, policy, seeds, start: int | None = None, warmup: int = 0) -> pd.DataFrame:
    rows = []
    for s in seeds:
        env = env_fn()
        rows.append({"seed": s, **kpis(run_episode(env, policy, s, start, warmup), env.stage_names)})
    df = pd.DataFrame(rows)
    df.insert(0, "policy", getattr(policy, "name", type(policy).__name__))
    return df

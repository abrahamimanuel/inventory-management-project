"""Low-bullwhip rule-based (s,Q) and (s,S) policies (a team method), run in our simulator.

Source: other_models/Rule_Based_Inventory_Policies/Rule_Based_Inventory_Policies.ipynb.
The method is kept as written there; only the simulator and its numbers are ours.

  1. Textbook parameters per stage from calibration demand, 95% cycle service (z = 1.65):
       safety stock = z * sqrt(L * sd^2 + mu^2 * var(L)),   s = ceil(mu * L + safety stock),
       Q = ceil(sqrt(2 * K * mu / h)),                        S = s + Q.
     Stage 0 uses customer demand. Each upstream stage uses the orders the stage below would
     have placed on calibration demand under the same rule (the notebook's replay).
  2. Validation tuning over 51 (lot factor, safety factor) pairs: lot factor scales Q,
     safety factor scales the safety stock. Among the pairs that keep same-day fill >= 95%
     and order volume within 5% of demand at every stage, pick the lowest daily factory
     bullwhip (ties: lower cost, then higher fill). If none qualifies, keep the textbook pair.
  3. (s,Q) orders exactly Q when the local inventory position is at or below s, and Q is at
     least floor(mu) + 1. (s,S) orders up to S.

What changes from the notebook, so the result is comparable with ours: lead times, holding
and fixed order costs come from our config (configs/default.yaml), the simulator is ours,
and tuning averages 5 lead-time seeds (100-104) where the notebook used one path. The
30 evaluation seeds (0-29) are never used for tuning. Because the notebook tunes on
validation, its validation scores are in-sample; only its test scores are out-of-sample.

Writes results/<SKU>/rule_based_params.json and results/<SKU>/rule_based_tuning.csv.
Usage:  python -m src.teammates.rule_based          (per product, INV_SKU)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.eval.metrics import kpis, run_episode
from src.utils import RESULTS, get_splits, load_config, make_env

POLICIES = ("sQ", "sS")
NAMES = {"sQ": "(s,Q) low-bullwhip rule", "sS": "(s,S) low-bullwhip rule"}
Z = 1.65                                   # 95% cycle service, as in the notebook
TUNE_SEEDS = range(100, 105)
CANDIDATES = [(1.0, 1.0)] + [(a, b) for a in (.15, .25, .4, .5, .6, .7, .8, .9, 1.0, 1.25)
                             for b in (1.0, 1.25, 1.5, 1.75, 2.0) if (a, b) != (1.0, 1.0)]
FILL_FLOOR, VOLUME_TOL = 0.95, 0.05


def params_file():
    return RESULTS / "rule_based_params.json"


class RuleBased:
    """Local-position (s,Q) or (s,S) rule with fixed unit parameters per stage."""

    def __init__(self, policy: str, s, Q, S, name: str | None = None, mu: float | None = None):
        self.policy = policy
        self.s, self.Q, self.S = (np.asarray(x, dtype=float) for x in (s, Q, S))
        self.name = name or NAMES[policy]
        self.mu = mu      # mean demand the parameters were set for (None: use them as they are)

    def act(self, env) -> np.ndarray:
        # unseen-product stress test: scale the unit parameters to the simulated product's
        # demand level, as our day-based rules do (ratio is 1 in every other scenario)
        r = env.mu / self.mu if self.mu else 1.0
        s, Q, S = self.s * r, self.Q * r, self.S * r
        ip = env.inventory_position()
        if self.policy == "sQ":
            return np.where(ip <= s, Q, 0.0)
        return np.where(ip <= s, np.maximum(0.0, np.ceil(S - ip)), 0.0)


def _lead(env):
    lo, hi = env.lt_min.astype(float), env.lt_max.astype(float)
    return (lo + hi) / 2, ((hi - lo + 1) ** 2 - 1) / 12


def _initial_ip(demand, env):
    """The notebook's common initial stock: echelon (s + Q) levels, split per stage."""
    mu, sd = demand.mean(), demand.std(ddof=1)
    L, vL = (x.cumsum() for x in _lead(env))
    s = np.ceil(mu * L + Z * np.sqrt(L * sd ** 2 + mu ** 2 * vL))
    Q = np.maximum(1, np.ceil(np.sqrt(2 * env.K * mu / env.h)))
    return np.maximum(0, np.diff(np.r_[0, s + Q]))


def calibrate(policy: str, cal_demand, env, lot: float = 1.0, safety: float = 1.0):
    demand = np.asarray(cal_demand, dtype=float)
    init = _initial_ip(demand, env)
    L, vL = _lead(env)
    s_all, Q_all = [], []
    for i in range(env.n):
        mu, sd = demand.mean(), demand.std(ddof=1)
        ss = safety * Z * np.sqrt(L[i] * sd ** 2 + mu ** 2 * vL[i])
        s = int(np.ceil(mu * L[i] + ss))
        Q = max(1, int(np.ceil(lot * max(1, np.ceil(np.sqrt(2 * env.K[i] * mu / env.h[i]))))))
        if policy == "sQ":
            Q = max(Q, int(np.floor(mu)) + 1)
        s_all.append(s)
        Q_all.append(Q)
        # replay: the orders this stage would place become the next stage's demand
        ip, orders = int(init[i]), []
        for d in demand:
            ip -= int(d)
            q = (Q if ip <= s else 0) if policy == "sQ" else (max(0, s + Q - ip) if ip <= s else 0)
            orders.append(q)
            ip += q
        demand = np.asarray(orders, dtype=float)
    s_all, Q_all = np.array(s_all), np.array(Q_all)
    return {"s": s_all.tolist(), "Q": Q_all.tolist(), "S": (s_all + Q_all).tolist()}


def score(pol, env_fn, seeds=TUNE_SEEDS) -> dict:
    rows, vol_ok = [], True
    for seed in seeds:
        env = env_fn()
        h = run_episode(env, pol, seed)
        rows.append(kpis(h, env.stage_names))
        D = h["demand"].sum()
        vol_ok &= bool(np.all(np.abs(h["orders"].sum(0) - D) <= max(1, VOLUME_TOL * D)))
    m = pd.DataFrame(rows).mean(numeric_only=True)
    return {"total_cost": m["total_cost"], "fill_rate": m["fill_rate"],
            "bullwhip_Factory": m["bullwhip_Factory"], "volume_ok": vol_ok}


def tune(cfg=None, verbose=True) -> dict:
    cfg = cfg or load_config()
    splits = get_splits(cfg)
    env_fn = lambda: make_env(cfg, "val", splits)        # noqa: E731
    env = env_fn()
    cal = splits["train"]["demand"]
    out, records = {}, []
    for policy in POLICIES:
        results = []
        for lot, safety in CANDIDATES:
            p = calibrate(policy, cal, env, lot, safety)
            r = score(RuleBased(policy, **p), env_fn)
            results.append((p, {"policy": policy, "lot_factor": lot, "safety_factor": safety, **r, **p}))
        ok = [(p, r) for p, r in results
              if r["volume_ok"] and r["fill_rate"] >= FILL_FLOOR and np.isfinite(r["bullwhip_Factory"])]
        status = "constraints met" if ok else "no feasible candidate, textbook kept"
        pool = ok or [results[0]]
        best_p, best_r = min(pool, key=lambda x: (x[1]["bullwhip_Factory"], x[1]["total_cost"], -x[1]["fill_rate"]))
        out[policy] = {**best_p, "lot_factor": best_r["lot_factor"], "safety_factor": best_r["safety_factor"],
                       "status": status, "textbook": results[0][0],
                       "val_tune_cost": best_r["total_cost"], "val_tune_fill": best_r["fill_rate"],
                       "val_tune_bullwhip_Factory": best_r["bullwhip_Factory"]}
        records += [dict(r, selected=(r is best_r)) for _, r in results]
        if verbose:
            t = results[0][1]
            print(f"{NAMES[policy]}: lot {best_r['lot_factor']}, safety {best_r['safety_factor']} ({status}); "
                  f"s={best_p['s']} Q={best_p['Q']}  val cost {best_r['total_cost']:,.0f} "
                  f"fill {best_r['fill_rate']:.3f} BW_F {best_r['bullwhip_Factory']:.2f}  "
                  f"(textbook: cost {t['total_cost']:,.0f} fill {t['fill_rate']:.3f} BW_F {t['bullwhip_Factory']:.2f})")
    RESULTS.mkdir(parents=True, exist_ok=True)
    params_file().write_text(json.dumps(out, indent=2))
    pd.DataFrame(records).to_csv(RESULTS / "rule_based_tuning.csv", index=False)
    return out


def load_policies(path=None, sku=None) -> list:
    path = path or params_file()
    if not path.exists():
        return []
    p = json.loads(path.read_text())
    mu = float(np.mean(get_splits(load_config(sku=sku))["train"]["demand"]))
    return [RuleBased(k, p[k]["s"], p[k]["Q"], p[k]["S"], mu=mu) for k in POLICIES if k in p]


if __name__ == "__main__":
    tune()

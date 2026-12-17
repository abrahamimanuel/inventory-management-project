"""Echelon-HAPPO on our simulator: an adapter with the interface of the original environment.py.

The original algorithm (other_models/Lars Model/src/algorithm.py) and classical-rule tuner
(classical.py) run unchanged: they import `environment`, and src.teammates.lars_train points
that name at this module. Only the simulator underneath changes, so the method is scored on
the same chain, lead times, costs, data split and seeds as every other policy in the study.

Kept from the original design
  * the 23 features per echelon (stock, backlog, open orders, gap to the local and echelon
    reorder point, units arriving in 1/2/3 days, recent orders received, weekday, SNAP,
    event, product one-hot), scaled by a week of mean demand as in the original;
  * the action: per echelon a correction to the reorder point s, the order size Q and the
    smoothing gain alpha of an echelon (s,S) anchor rule; event-driven decisions;
  * 180-day training episodes, the original reward scale and per-echelon cost for the mixed reward;
  * checkpoint selection on the whole calibration period (5 lead-time seeds), as in the original code.

Taken from our simulator instead
  * costs, lead times (1-3, 2-5, 3-7 days), order capacity and the event order in a day;
  * the textbook anchor values use the original formulas with our numbers: z from our retailer
    critical ratio b/(b+h) = 10/11, lead-time means and variances per leg, and Q from the
    EOQ of our fixed order cost (the original ORDER_CYCLE was the EOQ cycle of its own K).
  * one model per product (the original single model saw all three products with a one-hot
    flag; the flag is kept, it is just constant here).
"""
from __future__ import annotations

import json
from statistics import NormalDist

import numpy as np

from src.utils import get_splits, load_config, make_env, sku_dirs

SKUS = ["SKU_1", "SKU_2", "SKU_3"]
ECHELONS = ["store", "warehouse", "factory"]
EPISODE_DAYS = 180
OBS_SIZE = 23
ACTIONS_PER_AGENT = 3
SCORE_SEEDS = range(100, 105)
SPLIT = {"Calibration": "train", "Validation": "val", "Testing": "test"}

_CTX: dict = {}


def context(sku: str | None = None) -> dict:
    """Config and demand splits of a product (the active one by default), cached."""
    key = sku or load_config()["data"]["sku"]
    if key not in _CTX:
        cfg = load_config(sku=key)
        _CTX[key] = {"cfg": cfg, "splits": get_splits(cfg), "sku": key}
    return _CTX[key]


def anchor_file(sku: str):
    return sku_dirs(sku)[0] / "lars_anchor_params.json"


class SupplyChain:
    """The original SupplyChain interface on top of src.env.MultiEchelonInvEnv.

    env: wrap an existing environment (used for evaluation in our harness) instead of
    building one. window: days per episode (default 180 random days on Calibration,
    the whole period otherwise)."""

    def __init__(self, split="Calibration", sku=None, window="default", anchor=None,
                 event_driven=False, env=None):
        ctx = context(sku)
        self.sku, self.split, self.event_driven = ctx["sku"], split, event_driven
        self.window = (EPISODE_DAYS if split == "Calibration" else None) if window == "default" else window
        self.anchor = anchor or "tuned"
        part = SPLIT[split]
        if env is None:
            n = len(ctx["splits"][part]["demand"])
            kw = (dict(random_start=True, horizon=self.window) if self.window and self.window < n
                  else dict(random_start=False, horizon=n))
            env = make_env(ctx["cfg"], part, ctx["splits"], **kw)
        self.env = env
        self.cal = ctx["splits"][part]
        train = ctx["splits"]["train"]["demand"].astype(float)
        self.mean, std = float(train.mean()), float(train.std(ddof=1))
        # unseen-product stress test: the simulated product has another demand level. Scale the
        # textbook values to it, as our day-based rules scale with env.mu (ratio is 1 otherwise)
        r = env.mu / self.mean
        if abs(r - 1) > 1e-9:
            self.mean, std = self.mean * r, std * r

        e = env
        self.h, self.b, self.K = e.h.copy(), e.b.copy(), e.K.copy()
        z = NormalDist().inv_cdf(self.b[0] / (self.b[0] + self.h[0]))
        # lead-time assumptions of the config (as trained), even when a stress scenario changes them
        lt_min = np.array([x["min"] for x in ctx["cfg"]["env"]["lead_time"]])
        lt_max = np.array([x["max"] for x in ctx["cfg"]["env"]["lead_time"]])
        lt_mean = (lt_min + lt_max) / 2
        lt_var = ((lt_max - lt_min + 1) ** 2 - 1) / 12               # discrete uniform
        wait = lt_mean[0] + 1
        self.s = self.mean * wait + z * np.sqrt(wait * std ** 2 + self.mean ** 2 * lt_var[0])
        self.Q = np.sqrt(2 * self.K * self.mean / self.h)              # EOQ = mean x order cycle
        wait_e = np.cumsum(lt_mean) + 1                                # echelon i: legs 0..i + review
        self.s_echelon = self.mean * wait_e + z * np.sqrt(wait_e * std ** 2 + self.mean ** 2 * np.cumsum(lt_var))

        if self.anchor == "tuned":
            p = json.loads(anchor_file(self.sku).read_text())["echelon_sS"]
            self.anchor_s = self.s_echelon * np.array(p["s_mult"])
            self.anchor_Q = self.Q * np.array(p["Q_mult"])
            self.anchor_alpha = np.array(p.get("alpha", [1.0, 1.0, 1.0]))
        else:
            self.anchor_s, self.anchor_Q, self.anchor_alpha = self.s_echelon.copy(), self.Q.copy(), np.ones(3)
        self.start_episode()

    # ---- episode bookkeeping ---------------------------------------------------------
    def start_episode(self):
        self.trigger = self.anchor_s.copy()
        self.decided = np.zeros(3, bool)
        self.echelon_cost = np.zeros(3)

    @property
    def day(self):
        return self.env.t

    @property
    def days(self):
        return self.env.horizon

    def reset(self, seed=None, options=None):
        self.env.reset(seed=seed, options=options)
        self.start_episode()
        return self.observe(), {}

    # ---- what the agents see -----------------------------------------------------------
    def position(self, i):
        return self.env.inventory_position()[i]

    def echelon_position(self, i):
        return float(np.cumsum(self.env.inventory_position())[i])

    def observe(self):
        e, mean = self.env, self.mean
        today = min(e.start + e.t, len(self.cal["dow"]) - 1)
        week = mean * 7
        weekday = [0.0] * 7
        weekday[int(self.cal["dow"][today]) - 1] = 1.0
        ip = e.inventory_position()
        eip = np.cumsum(ip)
        on_order = e.pipeline.sum(axis=1) + np.append(e.backlog[1:], 0)   # ordered, not yet received
        obs = []
        for i in range(3):
            seen = e.incoming_hist[i]
            obs += [e.on_hand[i] / week, e.backlog[i] / week, on_order[i] / week,
                    (ip[i] - self.s) / week, (eip[i] - self.trigger[i]) / week,
                    *(e.pipeline[i, 0:3] / week),
                    seen[-1] / mean, np.mean(seen[-7:]) / mean, np.mean(seen[-28:]) / mean,
                    *weekday, float(self.cal["snap"][today]), float(self.cal["is_event"][today]),
                    *[float(self.sku == name) for name in SKUS]]
        return np.array(obs, np.float32)

    # ---- the original order rules (unchanged logic) ----------------------------------------------
    def orders_from_action(self, action):
        action = np.clip(action, -1, 1).reshape(3, ACTIONS_PER_AGENT)
        orders = []
        for i in range(3):
            s = self.anchor_s[i] * (1 + action[i, 0])
            Q = self.anchor_Q[i] * (1 + 0.5 * action[i, 1])
            a, base = action[i, 2], self.anchor_alpha[i]
            alpha = base + a * ((1 - base) if a > 0 else base)
            position = self.echelon_position(i)
            orders.append(max(0, round(Q + alpha * (s - position))) if position <= s else 0)
        return orders

    def orders_event(self, action):
        action = np.clip(action, -1, 1).reshape(3, ACTIONS_PER_AGENT)
        orders = []
        for i in range(3):
            position = self.echelon_position(i)
            self.decided[i] = position <= self.trigger[i]
            if not self.decided[i]:
                orders.append(0)
                continue
            Q = self.anchor_Q[i] * (1 + 0.5 * action[i, 1])
            a, base = action[i, 2], self.anchor_alpha[i]
            alpha = base + a * ((1 - base) if a > 0 else base)
            orders.append(max(0, round(Q + alpha * (self.trigger[i] - position))))
            self.trigger[i] = self.anchor_s[i] * (1 + 0.5 * action[i, 0])
        return orders

    # ---- one day -------------------------------------------------------------------------
    def run_day(self, orders):
        _, _, info = self.env.advance(orders)
        hist = self.env.history
        self.echelon_cost = hist["holding_cost"][-1] + hist["backlog_cost"][-1] + hist["order_cost"][-1]
        return info["cost"]

    def step(self, action):
        choose = self.orders_event if self.event_driven else self.orders_from_action
        cost = self.run_day(choose(action))
        scale = 100 * self.h[0] * self.mean * 7
        info = {"echelon_reward": -self.echelon_cost / scale, "decided": self.decided.copy()}
        return self.observe(), -cost / scale, False, self.env.t >= self.env.horizon, info


# ---- measuring a policy (the original calibration score, for checkpoint selection and tuning)---
def simulate(choose_orders, split, sku, seeds, anchor=None):
    chain = SupplyChain(split, sku, window=None, anchor=anchor)
    out = []
    for seed in seeds:
        chain.reset(seed=seed)
        while chain.env.t < chain.env.horizon:
            chain.run_day(choose_orders(chain))
        out.append({"cost_per_day": float(np.mean(chain.env.history["cost"][14:]))})   # 2-week warm-up
    return out


def calibration_score(choose_orders, sku=None, anchor=None):
    return float(np.mean([r["cost_per_day"] for r in simulate(choose_orders, "Calibration", sku, SCORE_SEEDS, anchor)]))


class LarsPolicy:
    """Plug an Echelon-HAPPO model (or one of its rules) into our evaluation harness (src.eval.metrics)."""

    def __init__(self, choose_orders, name, split, sku, event_driven=True, anchor=None):
        self.choose, self.name, self.split, self.sku = choose_orders, name, split, sku
        self.event_driven, self.anchor = event_driven, anchor
        self.chain = None

    def act(self, env):
        if self.chain is None or self.chain.env is not env or env.t == 0:
            self.chain = SupplyChain(self.split, self.sku, env=env, event_driven=self.event_driven,
                                     anchor=self.anchor)
        return np.asarray(self.choose(self.chain), dtype=float)

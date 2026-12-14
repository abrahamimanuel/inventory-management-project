"""Classical (non-AI) replenishment policies.

Every policy implements ``act(env) -> np.ndarray`` of order quantities per stage and
reads only information a real planner would have: local inventory position,
past demand and incoming orders. Parameters are expressed in *days of mean
demand* so they carry over to other SKUs.
"""
from __future__ import annotations

import numpy as np


class PassThrough:
    """Naive policy: each stage re-orders exactly what it was asked for yesterday.

    The retailer orders yesterday's customer demand, and each upstream stage
    orders what its downstream customer ordered. This is a "no-planning" reference.
    """
    name = "Pass-through"

    def act(self, env) -> np.ndarray:
        s = env.state_dict()
        incoming = np.empty(env.n)
        incoming[0] = s["demand_hist"][-1]
        incoming[1:] = s["last_order"][:-1]
        return incoming


class BaseStock:
    """Installation base-stock (order-up-to S): q_i = max(0, S_i - IP_i)."""
    name = "Base-stock"

    def __init__(self, S_days):
        self.S_days = np.asarray(S_days, dtype=float)

    def act(self, env) -> np.ndarray:
        S = self.S_days * env.mu
        return np.maximum(0.0, S - env.inventory_position())


class sS:
    """(s, S) policy: when IP_i <= s_i, order up to S_i, otherwise order nothing.
    This is the optimal policy structure for a single stage with fixed ordering
    costs (Scarf, 1960), so it is the strongest classical baseline here."""
    name = "(s, S)"

    def __init__(self, s_days, S_days):
        self.s_days = np.asarray(s_days, dtype=float)
        self.S_days = np.asarray(S_days, dtype=float)

    def act(self, env) -> np.ndarray:
        s, S = self.s_days * env.mu, self.S_days * env.mu
        ip = env.inventory_position()
        return np.where(ip <= s, np.maximum(0.0, S - ip), 0.0)


class SQ:
    """(s, nQ) reorder-point policy. When IP_i <= s_i, order the smallest multiple
    of Q_i that lifts IP above s_i. Batch size Q trades fixed ordering cost
    against holding cost, as in the classical EOQ trade-off."""
    name = "(s, Q)"

    def __init__(self, s_days, Q_days):
        self.s_days = np.asarray(s_days, dtype=float)
        self.Q_days = np.asarray(Q_days, dtype=float)

    def act(self, env) -> np.ndarray:
        s, Q = self.s_days * env.mu, np.maximum(self.Q_days * env.mu, 1.0)
        ip = env.inventory_position()
        n = np.where(ip <= s, np.ceil((s - ip + 1) / Q), 0.0)
        return n * Q

"""Multi-echelon (serial) inventory environment with stochastic lead times.

Chain:  customer <- Retailer (0) <- Warehouse (1) <- Factory (2) <- raw supplier (unlimited)

Daily event sequence (period t):
  1. Arrivals: shipments whose lead time ends today are added to on-hand.
  2. Retailer serves customer demand D_t (outstanding backlog first, FIFO).
     Unmet demand is backlogged.
  3. Each stage i places an order q_i with its upstream stage i+1
     (the Factory orders from the unlimited raw supplier).
  4. Upstream stages ship min(on_hand, backlog_owed + q_i). Each shipment gets a
     random lead time L ~ U{min..max} (+ optional disruption delay) and enters
     the pipeline. Anything not shipped becomes upstream backlog.
  5. Cost_t = sum_i  h_i * on_hand_i + b_i * backlog_i
                     + K_i * 1[q_i > 0] + c_i * q_i

``step_orders(q)`` takes raw integer order quantities; the classical baselines use it.
The Gymnasium ``step(action)`` turns an RL action in [-1, 1] per stage into orders. The
action is read as an order-up-to target (default), an (s, S) pair, or a raw quantity.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class MultiEchelonInvEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, demand: np.ndarray, cfg: dict, dow: np.ndarray | None = None,
                 demand_mean: float | None = None, random_start: bool = True,
                 horizon: int | None = None, action_mode: str = "order_up_to",
                 reward_scale: float | None = None, bullwhip_penalty: float = 0.0,
                 obs_lead_time: bool = False, forced_disruption: tuple | None = None,
                 obs_mode: str = "global"):
        super().__init__()
        env_cfg, cost_cfg = cfg["env"], cfg["costs"]
        self.demand_series = np.asarray(demand, dtype=np.int64)
        self.dow_series = (np.asarray(dow, dtype=np.int64) if dow is not None
                           else np.arange(len(self.demand_series)) % 7 + 1)
        # Scale used for normalisation and capacities. Pass the training-period mean
        # when building val/test envs so nothing leaks from the evaluation period.
        self.mu = float(demand_mean if demand_mean is not None else self.demand_series.mean())
        self.stage_names = tuple(env_cfg["stage_names"])
        self.n = len(self.stage_names)
        self.random_start = random_start
        self.horizon = min(horizon or env_cfg["horizon"], len(self.demand_series))
        self.action_mode = action_mode
        self.bullwhip_penalty = bullwhip_penalty
        self.obs_lead_time = obs_lead_time      # add recent realised lead times to the observation
        # "global": one centralised observation of the whole chain (single-agent PPO)
        # "local":  concatenation of one local block per tier (multi-agent, decentralised
        #           execution). Tier i's block holds only what that tier could know:
        #           its own stock/backlog/pipeline and the orders it receives (the retailer
        #           sees customer demand, the warehouse sees retailer orders, and so on)
        self.obs_mode = obs_mode
        # (start_day, end_day, prob): scripted supplier disruption window (used by the demo)
        self.forced_disruption = forced_disruption

        self.lt_min = np.array([lt["min"] for lt in env_cfg["lead_time"]])
        self.lt_max = np.array([lt["max"] for lt in env_cfg["lead_time"]])
        self.base_lt_max = self.lt_max.copy()
        d = env_cfg["disruption"]
        self.disrupt_p, self.disrupt_lo, self.disrupt_hi = d["prob"], d["extra_min"], d["extra_max"]
        self.base_disrupt_p = self.disrupt_p
        # Domain randomisation (robust training): each episode samples a lead-time
        # spread multiplier and a disruption probability from these ranges.
        rnd = env_cfg.get("randomize") or {}
        self.rand_spread = rnd.get("lt_spread")          # e.g. [0.5, 2.5]
        self.rand_disrupt = rnd.get("disruption_prob")   # e.g. [0.0, 0.2]
        worst_max = self.lt_max.copy()
        if self.rand_spread:
            worst_max = self.lt_min + np.ceil((self.lt_max - self.lt_min) * self.rand_spread[1]).astype(int)
        may_disrupt = (self.disrupt_p > 0 or (self.rand_disrupt and self.rand_disrupt[1] > 0)
                       or forced_disruption is not None)
        self.max_lead = int(worst_max.max() + (self.disrupt_hi if may_disrupt else 0))

        self.init_inv = np.round(np.array(env_cfg["init_inventory_days"]) * self.mu)
        self.max_order = np.ceil(np.maximum(np.array(env_cfg["max_order_mult"]) * self.mu,
                                            env_cfg.get("max_order_min_units", 0)))
        self.max_target = np.array(env_cfg["max_target_days"]) * self.mu
        self.k_hist = env_cfg["demand_history"]

        self.h = np.array(cost_cfg["holding"], dtype=float)
        self.b = np.array(cost_cfg["backlog"], dtype=float)
        self.K = np.array(cost_cfg["fixed_order"], dtype=float)
        if cost_cfg.get("fixed_order_ref_demand"):     # fixed cost scaled to this product's volume
            self.K = self.K * self.mu / float(cost_cfg["fixed_order_ref_demand"])
        self.c = np.array(cost_cfg["unit_order"], dtype=float)
        # Reward scale: the holding cost of 5 days of mean demand sitting at every stage for one day
        self.reward_scale = reward_scale or float(self.h.sum() * self.mu * 5)

        # s_S: per stage an order-up-to level S and a reorder point s = frac * S
        #      (a state-dependent (s, S) policy, so the agent can batch orders)
        # order_up_to: per stage a target S, order S - IP every day
        # quantity: per stage a raw order quantity
        act_dim = 2 * self.n if action_mode == "s_S" else self.n
        self.action_space = spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)
        if obs_mode == "local":
            self.local_dim = 6 + self.k_hist + 1 + 2 + 1 + (1 if obs_lead_time else 0)
            obs_dim = self.n * self.local_dim
        elif obs_mode == "global":
            obs_dim = self.n * 6 + self.k_hist + 1 + 2 + 1 + (self.n if obs_lead_time else 0)
        else:
            raise ValueError(obs_mode)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------ state
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        max_start = len(self.demand_series) - self.horizon
        if "start" in options:
            self.start = int(options["start"])
        elif self.random_start and max_start > 0:
            self.start = int(self.np_random.integers(0, max_start + 1))
        else:
            self.start = 0
        if self.rand_spread:
            s = self.np_random.uniform(*self.rand_spread)
            self.lt_max = self.lt_min + np.round((self.base_lt_max - self.lt_min) * s).astype(int)
        if self.rand_disrupt:
            self.disrupt_p = float(self.np_random.uniform(*self.rand_disrupt))
        self.recent_lt = [[(lo + hi) / 2] * 10 for lo, hi in zip(self.lt_min, self.lt_max)]
        self.t = 0
        self.on_hand = self.init_inv.astype(np.int64).copy()
        self.backlog = np.zeros(self.n, dtype=np.int64)        # what stage i owes downstream
        self.pipeline = np.zeros((self.n, self.max_lead + 1), dtype=np.int64)  # [stage, days-until-arrival]
        self.last_order = np.zeros(self.n, dtype=np.int64)
        # warm-start demand history with the mean so the first obs is sensible
        self.demand_hist = [int(round(self.mu))] * max(self.k_hist, 28)
        # orders received by each tier (tier 0 receives customer demand)
        self.incoming_hist = [[int(round(self.mu))] * max(self.k_hist, 28) for _ in range(self.n)]
        self.history = {k: [] for k in ("demand", "orders", "shipped", "on_hand", "backlog",
                                        "holding_cost", "backlog_cost", "order_cost", "cost",
                                        "filled_new", "lead_times")}
        return self._obs(), {}

    def inventory_position(self) -> np.ndarray:
        """IP_i = on-hand + in-transit + owed-by-upstream - owed-to-downstream."""
        ip = self.on_hand + self.pipeline.sum(axis=1) - self.backlog
        ip[:-1] += self.backlog[1:]                    # stage i+1's backlog is owed to stage i
        return ip

    def state_dict(self) -> dict:
        """Read-only state for classical policies."""
        return {"on_hand": self.on_hand.copy(), "backlog": self.backlog.copy(),
                "pipeline": self.pipeline.copy(), "ip": self.inventory_position(),
                "t": self.t, "demand_hist": list(self.demand_hist), "mu": self.mu,
                "last_order": self.last_order.copy()}

    def _obs(self) -> np.ndarray:
        if self.obs_mode == "local":
            return self._obs_local()
        mu = self.mu
        owed_by_up = np.append(self.backlog[1:], 0)
        per_stage = np.concatenate([
            self.on_hand / mu, self.backlog / mu, self.pipeline.sum(axis=1) / mu,
            owed_by_up / mu, self.inventory_position() / mu, self.last_order / mu,
        ])
        hist = np.array(self.demand_hist[-self.k_hist:]) / mu
        mean28 = np.array([np.mean(self.demand_hist[-28:]) / mu])
        idx = min(self.start + self.t, len(self.dow_series) - 1)
        ang = 2 * np.pi * (self.dow_series[idx] - 1) / 7
        dow = np.array([np.sin(ang), np.cos(ang)])
        remaining = np.array([1 - self.t / self.horizon])
        parts = [per_stage, hist, mean28, dow, remaining]
        if self.obs_lead_time:
            parts.append(np.array([np.mean(r[-10:]) for r in self.recent_lt]) / 10)
        return np.concatenate(parts).astype(np.float32)

    def _obs_local(self) -> np.ndarray:
        mu = self.mu
        owed_by_up = np.append(self.backlog[1:], 0)
        ip = self.inventory_position()
        pipe = self.pipeline.sum(axis=1)
        idx = min(self.start + self.t, len(self.dow_series) - 1)
        ang = 2 * np.pi * (self.dow_series[idx] - 1) / 7
        shared = [np.sin(ang), np.cos(ang), 1 - self.t / self.horizon]   # calendar: public info
        blocks = []
        for i in range(self.n):
            inc = self.incoming_hist[i]
            b = [self.on_hand[i] / mu, self.backlog[i] / mu, pipe[i] / mu, owed_by_up[i] / mu,
                 ip[i] / mu, self.last_order[i] / mu, *(np.array(inc[-self.k_hist:]) / mu),
                 np.mean(inc[-28:]) / mu, *shared]
            if self.obs_lead_time:
                b.append(np.mean(self.recent_lt[i][-10:]) / 10)
            blocks.append(b)
        return np.asarray(blocks, dtype=np.float32).ravel()

    # ------------------------------------------------------------- dynamics
    def action_to_orders(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=float), -1, 1)
        frac = (a + 1) / 2
        if self.action_mode == "s_S":
            S = frac[:self.n] * self.max_target
            s = frac[self.n:] * S
            ip = self.inventory_position()
            q = np.where(ip <= s, np.maximum(0, S - ip), 0.0)
        elif self.action_mode == "order_up_to":
            target = frac * self.max_target
            q = np.maximum(0, target - self.inventory_position())
        elif self.action_mode == "quantity":
            q = frac * self.max_order
        else:
            raise ValueError(self.action_mode)
        return q

    def step(self, action):
        return self.step_orders(self.action_to_orders(action))

    def step_orders(self, orders):
        reward, truncated, info = self.advance(orders)
        return self._obs(), reward, False, truncated, info

    def advance(self, orders):
        """Simulate one day without building the RL observation (fast path for baselines)."""
        q = np.clip(np.round(np.asarray(orders, dtype=float)), 0, self.max_order).astype(np.int64)
        D = int(self.demand_series[self.start + self.t])

        # 1. arrivals
        self.on_hand += self.pipeline[:, 0]
        self.pipeline[:, :-1] = self.pipeline[:, 1:]
        self.pipeline[:, -1] = 0

        # 2. retailer serves backlog first, then new demand
        serve_bl = min(self.on_hand[0], self.backlog[0])
        self.on_hand[0] -= serve_bl
        self.backlog[0] -= serve_bl
        filled_new = min(self.on_hand[0], D)
        self.on_hand[0] -= filled_new
        self.backlog[0] += D - filled_new

        # 3-4. orders flow upstream; shipments flow downstream with random lead times
        shipped = np.zeros(self.n, dtype=np.int64)
        lts = np.zeros(self.n, dtype=np.int64)
        for i in range(self.n):
            if i + 1 < self.n:                      # internal supplier with finite stock
                up = i + 1
                due = self.backlog[up] + q[i]
                ship = min(self.on_hand[up], due)
                self.on_hand[up] -= ship
                self.backlog[up] = due - ship
            else:                                   # raw supplier: always ships in full
                ship = q[i]
            if ship > 0:
                L = int(self.np_random.integers(self.lt_min[i], self.lt_max[i] + 1))
                p = self.disrupt_p
                if self.forced_disruption and self.forced_disruption[0] <= self.t < self.forced_disruption[1]:
                    p = self.forced_disruption[2]
                if p > 0 and self.np_random.random() < p:
                    L += int(self.np_random.integers(self.disrupt_lo, self.disrupt_hi + 1))
                L = min(L, self.max_lead + 1)
                self.pipeline[i, L - 1] += ship     # index 0 arrives tomorrow
                lts[i] = L
                self.recent_lt[i].append(L)
            shipped[i] = ship

        # 5. costs
        hold = self.h * self.on_hand
        bl = self.b * self.backlog
        oc = self.K * (q > 0) + self.c * q
        cost = float(hold.sum() + bl.sum() + oc.sum())

        self.last_order = q
        self.demand_hist.append(D)
        self.incoming_hist[0].append(D)
        for i in range(1, self.n):
            self.incoming_hist[i].append(int(q[i - 1]))
        for k, v in (("demand", D), ("orders", q.copy()), ("shipped", shipped),
                     ("on_hand", self.on_hand.copy()), ("backlog", self.backlog.copy()),
                     ("holding_cost", hold), ("backlog_cost", bl), ("order_cost", oc),
                     ("cost", cost), ("filled_new", filled_new), ("lead_times", lts)):
            self.history[k].append(v)

        self.t += 1
        truncated = self.t >= self.horizon
        reward = -cost / self.reward_scale
        if self.bullwhip_penalty > 0 and len(self.history["orders"]) > 1:
            dq = (self.history["orders"][-1] - self.history["orders"][-2]) / self.mu
            reward -= self.bullwhip_penalty * float(np.sum(dq ** 2))
        info = {"cost": cost, "demand": D, "orders": q}
        return reward, truncated, info

    def get_history(self) -> dict[str, np.ndarray]:
        return {k: np.array(v) for k, v in self.history.items()}

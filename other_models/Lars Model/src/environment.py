"""The supply chain: factory -> warehouse -> store -> customers.

Used by every method (our MAPPO, the library, the classical rules), so they
are all compared on exactly the same simulation.

Changes in this version
  * Echelon policy: each echelon looks at its ECHELON inventory position
    (its own stock + everything downstream + in transit - customer backlog)
    and has its own reorder point that covers the whole lead time down to
    the customer (Clark-Scarf idea for serial supply chains).
  * Anchor: action 0 = the echelon (s,S) policy with the parameters tuned in
    tune_classical.py, so the RL only has to learn corrections to a strong rule.
  * Observation: + units arriving in 1, 2 and 3 days, + echelon gap to the
    reorder point (makes the state close to Markov under random lead times).
  * Smoothing gain alpha (3rd action per echelon): when an order is triggered,
    order Q + alpha * (s - echelon position). alpha = 1 is (s,S), alpha = 0 is a
    fixed batch Q; smaller alpha passes less of the demand noise upstream.
"""
import json
from pathlib import Path
from statistics import NormalDist

import gymnasium as gym
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SKUS = ['SKU_1', 'SKU_2', 'SKU_3']
ECHELONS = ['store', 'warehouse', 'factory']

# ---- Assumptions (M5 has no costs and no lead times) -------------------------
LEAD_TIMES = [1, 2, 3]               # days, random for every shipment
HOLDING_RATE = 0.25                  # per year, share of the sell price
HOLDING_FACTOR = [1.0, 0.75, 0.5]    # store, warehouse, factory
BACKLOG_FACTOR = 9                   # backlog penalty = 9 x holding cost
ORDER_CYCLE = [7, 14, 28]            # days one order should cover (sets the fixed order cost)
EPISODE_DAYS = 180                   # length of one training episode
OBS_SIZE = 23                        # numbers each echelon observes
ACTIONS_PER_AGENT = 3                # reorder point s, order size Q, smoothing gain alpha
EVAL_SPLIT = 'Validation'            # change to 'Testing' once, for the final report

# What action 0 means for the RL agents:
#   'tuned'    = echelon (s,S) with parameters from tune_classical.py (run it first)
#   'textbook' = echelon (s,S) with the textbook formulas below
ANCHOR = 'tuned'
PARAMS_FILE = ROOT / 'results' / 'classical_params.json'

DATA = pd.read_csv(ROOT / 'data' / 'processed' / 'final_filtered_dataset.csv')


def load_tuned_params():
    if not PARAMS_FILE.exists():
        raise FileNotFoundError(
            f'{PARAMS_FILE} not found. Run  python src/tune_classical.py  first, '
            "or set ANCHOR = 'textbook' in environment.py.")
    return json.loads(PARAMS_FILE.read_text())


class SupplyChain(gym.Env):
    """Every day each echelon orders from the one above it.

    window: days per episode. Default = EPISODE_DAYS (random window) for
            Calibration and the whole period otherwise. None = whole period.
    """

    def __init__(self, split='Calibration', sku=None, window='default', anchor=None,
                 event_driven=False):
        self.split, self.fixed_sku, self.event_driven = split, sku, event_driven
        self.window = (EPISODE_DAYS if split == 'Calibration' else None) if window == 'default' else window
        self.anchor = anchor or ANCHOR
        self.tuned = load_tuned_params()['echelon_sS'] if self.anchor == 'tuned' else None
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3 * OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (3 * ACTIONS_PER_AGENT,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.sku = self.fixed_sku or SKUS[rng.integers(3)]
        rows = DATA[DATA.SKU_Label == self.sku].sort_values('date')
        train = rows[rows.Period == 'Calibration']
        self.mean, std = train.Demand.mean(), train.Demand.std()

        # training: a random window; otherwise the whole period
        data = rows[rows.Period == self.split]
        if self.window is not None and self.window < len(data):
            start = rng.integers(len(data) - self.window)
            data = data.iloc[start:start + self.window]
        self.demand = data.Demand.to_numpy()
        self.weekday = data.wday.to_numpy()
        self.snap = data.snap.to_numpy()
        self.event = (data.event_name_1 != 'NoEvent').to_numpy()
        self.days, self.day = len(data), 0
        self.lead = rng.choice(LEAD_TIMES, size=(3, self.days))

        # costs
        self.h = train.sell_price.mean() * HOLDING_RATE / 365 * np.array(HOLDING_FACTOR)
        self.b = BACKLOG_FACTOR * self.h
        self.K = self.h * self.mean * np.array(ORDER_CYCLE) ** 2 / 2   # fixed cost per order

        # textbook reorder point and order quantity (single stage, local position)
        z = NormalDist().inv_cdf(BACKLOG_FACTOR / (BACKLOG_FACTOR + 1))
        wait = np.mean(LEAD_TIMES) + 1
        self.s = self.mean * wait + z * np.sqrt(wait * std**2 + self.mean**2 * np.var(LEAD_TIMES))
        self.Q = self.mean * np.array(ORDER_CYCLE)

        # textbook ECHELON reorder points: echelon i covers i+1 random lead times
        # (store: 1 leg, warehouse: 2 legs, factory: 3 legs) + 1 day review
        legs = np.arange(1, 4)
        wait_e = legs * np.mean(LEAD_TIMES) + 1
        self.s_echelon = (self.mean * wait_e
                          + z * np.sqrt(wait_e * std**2 + self.mean**2 * legs * np.var(LEAD_TIMES)))

        # anchor = the policy that action 0 gives (multipliers on s_echelon and Q)
        if self.tuned is not None:
            p = self.tuned[self.sku]
            self.anchor_s = self.s_echelon * np.array(p['s_mult'])
            self.anchor_Q = self.Q * np.array(p['Q_mult'])
            self.anchor_alpha = np.array(p.get('alpha', [1.0, 1.0, 1.0]))
        else:
            self.anchor_s, self.anchor_Q = self.s_echelon.copy(), self.Q.copy()
            self.anchor_alpha = np.ones(3)

        # reorder point each echelon is currently waiting for (event-driven decisions)
        self.trigger = self.anchor_s.copy()
        self.decided = np.zeros(3, bool)

        # state of the chain
        self.stock = [round(self.s + q / 2) for q in self.Q]
        self.backlog = [0, 0, 0]
        self.on_order = [0, 0, 0]
        self.arriving = np.zeros((3, self.days + max(LEAD_TIMES) + 1), int)
        # what each echelon was asked for: customers, store orders, warehouse orders
        self.received = [[self.mean] * 28 for _ in range(3)]
        self.log = []
        return self.observe(), {}

    # ---- what the agents see -------------------------------------------------
    def position(self, i):
        """Local inventory position = stock + not yet received - backlog."""
        return self.stock[i] + self.on_order[i] - self.backlog[i]

    def echelon_position(self, i):
        """Echelon inventory position of echelon i.

        = stock at i and below + in transit to them + i's open orders
          - customer backlog.
        Equal to the sum of the local positions of i and every echelon below it:
        what an upstream echelon still owes downstream cancels out.
        """
        return sum(self.position(j) for j in range(i + 1))

    def observe(self):
        today = min(self.day, self.days - 1)
        obs = []
        week = self.mean * 7
        weekday = [0] * 7
        weekday[self.weekday[today] - 1] = 1
        for i in range(3):
            seen = self.received[i]
            pipeline = self.arriving[i, self.day + 1:self.day + 4] / week   # arrives in 1,2,3 days
            obs += [self.stock[i] / week, self.backlog[i] / week, self.on_order[i] / week,
                    (self.position(i) - self.s) / week,
                    (self.echelon_position(i) - self.trigger[i]) / week,
                    *pipeline,
                    seen[-1] / self.mean, sum(seen[-7:]) / 7 / self.mean,
                    sum(seen[-28:]) / 28 / self.mean,
                    *weekday, self.snap[today], self.event[today],
                    *[self.sku == name for name in SKUS]]
        return np.array(obs, np.float32)

    # ---- one day -------------------------------------------------------------
    def orders_from_action(self, action):
        """Per echelon the action moves the reorder point s, the order size Q and
        the smoothing gain alpha. 0 = anchor (tuned or textbook echelon policy).

        Once the ECHELON position is s or lower, order Q + alpha * (s - position).
        """
        action = np.clip(action, -1, 1).reshape(3, ACTIONS_PER_AGENT)
        orders = []
        for i in range(3):
            s = self.anchor_s[i] * (1 + action[i, 0])
            Q = self.anchor_Q[i] * (1 + 0.5 * action[i, 1])
            a, base = action[i, 2], self.anchor_alpha[i]        # -1 -> 0, 0 -> anchor, +1 -> 1
            alpha = base + a * ((1 - base) if a > 0 else base)
            position = self.echelon_position(i)
            orders.append(max(0, round(Q + alpha * (s - position))) if position <= s else 0)
        return orders

    def orders_event(self, action):
        """Event-driven version: echelon i only decides when its echelon position
        has reached its current reorder point (self.trigger). Then it sets
          this order:  Q * (1 + 0.5 a_Q) + alpha * (trigger - position)
          next cycle:  reorder point = anchor s * (1 + 0.5 a_s)
        On other days its action is ignored (self.decided[i] = False), so
        exploration noise can no longer fire orders at random.
        0 = anchor rule exactly.
        """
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

    def _ship(self, i, units):
        """Send units to echelon i; they arrive after a random lead time."""
        if units > 0:
            self.arriving[i, self.day + self.lead[i, self.day]] += units

    def run_day(self, orders):
        for i in range(3):
            self.on_order[i] += orders[i]
            self.received[i].append(self.demand[self.day] if i == 0 else orders[i - 1])

        self._ship(2, orders[2])               # outside supplier always delivers
        for i in (1, 2):                       # warehouse -> store, factory -> warehouse
            owed = self.backlog[i] + orders[i - 1]
            sent = min(self.stock[i], owed)
            self.stock[i] -= sent
            self.backlog[i] = owed - sent
            self._ship(i - 1, sent)

        demand = self.demand[self.day]         # customers
        owed = self.backlog[0] + demand
        sold = min(self.stock[0], owed)
        served_today = max(0, sold - self.backlog[0])
        self.stock[0] -= sold
        self.backlog[0] = owed - sold

        # cost of each echelon (used for the mixed reward), and of the chain
        self.echelon_cost = (self.h * np.array(self.stock) + self.b * np.array(self.backlog)
                             + self.K * (np.array(orders) > 0))
        holding = float(np.dot(self.h, self.stock))
        penalty = float(np.dot(self.b, self.backlog))
        ordering = float(np.dot(self.K, np.array(orders) > 0))
        self.log.append([demand, served_today, holding, penalty, ordering, *orders])

        self.day += 1                          # next morning: deliveries arrive
        for i in range(3):
            self.stock[i] += self.arriving[i, self.day]
            self.on_order[i] -= self.arriving[i, self.day]
        return holding + penalty + ordering

    def step(self, action):
        choose = self.orders_event if self.event_driven else self.orders_from_action
        cost = self.run_day(choose(action))
        scale = 100 * self.h[0] * self.mean * 7               # keeps rewards small
        info = {'echelon_reward': -self.echelon_cost / scale,  # own cost of each echelon
                'decided': self.decided.copy()}                # who made a decision today
        return self.observe(), -cost / scale, False, self.day >= self.days, info


# ---- measuring a policy ------------------------------------------------------
def simulate(choose_orders, split, sku, seeds, anchor=None):
    """Run a policy over a whole period for each seed; return one dict per run."""
    env = SupplyChain(split, sku, window=None, anchor=anchor)
    results = []
    for seed in seeds:                         # same lead times for every policy
        env.reset(seed=seed)
        while env.day < env.days:
            env.run_day(choose_orders(env))
        log = np.array(env.log[14:], float)              # skip a 2-week warm-up
        demand, served, holding, penalty, ordering = log[:, :5].T
        results.append({
            'cost_per_day': (holding + penalty + ordering).mean(),
            'holding': holding.mean(), 'backlog': penalty.mean(), 'ordering': ordering.mean(),
            'fill_rate': served.sum() / demand.sum(),
            **{f'bullwhip_{name}': log[:, 5 + i].var() / demand.var()
               for i, name in enumerate(ECHELONS)},
        })
    return results


def evaluate(choose_orders, split=EVAL_SPLIT, runs=10, anchor=None, skus=SKUS):
    """choose_orders(env) returns 3 order quantities. One row per SKU."""
    table = [{'sku': sku, **pd.DataFrame(simulate(choose_orders, split, sku, range(runs), anchor)).mean()}
             for sku in skus]
    return pd.DataFrame(table)


SCORE_SEEDS = range(100, 105)          # lead-time draws used for model selection


def calibration_score(choose_orders):
    """Mean cost per day over the WHOLE calibration period, all SKUs.

    Used to pick the best training checkpoint, so Validation and Testing stay
    untouched (the classical rules are tuned on the same score).
    """
    return float(np.mean([r['cost_per_day'] for sku in SKUS
                          for r in simulate(choose_orders, 'Calibration', sku, SCORE_SEEDS)]))
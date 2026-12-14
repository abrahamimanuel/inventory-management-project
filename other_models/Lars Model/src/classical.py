"""Classical inventory rules, each with per-echelon multipliers that can be tuned.

Multipliers of 1 = textbook values from the environment.
  (s,Q)            local position; when it is s or lower, order batches of Q
  base-stock       local position; every day, order back up to s
  echelon (s,S)    ECHELON position; when it is s or lower, order Q + alpha*(s - position)
                   (alpha = 1: order up to s + Q; alpha < 1: smoothed)
"""
import numpy as np

ONES = [1.0, 1.0, 1.0]


def sq_rule(s_mult=ONES, Q_mult=ONES):
    def rule(env):
        orders = []
        for i in range(3):
            s, Q = round(env.s * s_mult[i]), max(1, round(env.Q[i] * Q_mult[i]))
            short = s - env.position(i)
            orders.append((short // Q + 1) * Q if short >= 0 else 0)
        return orders
    return rule


def base_stock_rule(s_mult=ONES, Q_mult=None):      # Q_mult unused, same signature
    def rule(env):
        return [max(0, round(env.s * s_mult[i]) - env.position(i)) for i in range(3)]
    return rule


def echelon_rule(s_mult=ONES, Q_mult=ONES, alpha=ONES):
    def rule(env):
        orders = []
        for i in range(3):
            s = env.s_echelon[i] * s_mult[i]
            Q = env.Q[i] * Q_mult[i]
            position = env.echelon_position(i)
            orders.append(max(0, round(Q + alpha[i] * (s - position))) if position <= s else 0)
        return orders
    return rule


RULES = {                       # key: (name in tables, rule factory, which multipliers to tune)
    'sq':         ('(s,Q) rule',          sq_rule,         ('s', 'Q')),
    'base_stock': ('Base-stock rule',     base_stock_rule, ('s',)),
    'echelon_sS': ('Echelon (s,S) rule',  echelon_rule,    ('s', 'Q')),
}


def tune(rule_factory, which, cost, passes=4, steps=(0.6, 0.8, 0.9, 1.1, 1.25, 1.6)):
    """Coordinate search on the multipliers.

    cost(rule) -> mean cost per day. Changes one multiplier at a time
    (s of store, s of warehouse, ..., Q of factory), keeps any improvement,
    and repeats until a full pass finds nothing better.
    """
    params = {'s': list(ONES), 'Q': list(ONES)}
    best = cost(rule_factory(params['s'], params['Q']))
    for _ in range(passes):
        improved = False
        for name in which:
            for i in range(3):
                for step in steps:
                    trial = {k: list(v) for k, v in params.items()}
                    trial[name][i] = float(np.clip(params[name][i] * step, 0.05, 20))
                    c = cost(rule_factory(trial['s'], trial['Q']))
                    if c < best - 1e-9:
                        best, params, improved = c, trial, True
        if not improved:
            break
    return {'s_mult': params['s'], 'Q_mult': params['Q'], 'calibration_cost': best}
"""Step 4: run existing methods on the same data.

1. PPO from the Stable-Baselines3 library: ONE agent that sees everything and
   sets all orders (same environment, anchor, seeds and checkpoint selection
   as our MAPPO).
2. Classical inventory rules: (s,Q), base-stock and echelon (s,S), each with
   textbook values AND with values tuned on calibration (tune_classical.py).
3. Smoothing trade-off: the tuned echelon rule with a fixed alpha from 1 to 0
   (cost vs. bullwhip), saved to results/alpha_tradeoff.csv.
"""
import copy

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from classical import RULES, echelon_rule
from environment import ROOT, SupplyChain, calibration_score, evaluate, load_tuned_params

torch.set_num_threads(1)
tuned = load_tuned_params()
SEEDS = [0, 1, 2]
ITERATIONS, COPIES, DAYS = 200, 16, 180


def sb3_rule(model):
    return lambda env: env.orders_from_action(model.predict(env.observe(), deterministic=True)[0])


class KeepBest(BaseCallback):
    """Score on calibration at the start and every 20 rollouts; keep the best policy."""

    def __init__(self, every=20):
        super().__init__()
        self.every, self.rollouts, self.best = every, 0, None

    def check(self):
        s = calibration_score(sb3_rule(self.model))
        if self.best is None or s < self.best[0]:
            self.best = (s, self.rollouts, copy.deepcopy(self.model.policy.state_dict()))

    def _on_training_start(self):
        self.check()                                    # iteration 0 = the anchor rule

    def _on_rollout_end(self):
        self.rollouts += 1                              # (scored before this rollout's update)
        if self.rollouts % self.every == 0:
            self.check()

    def _on_step(self):
        return True


# ---- the library -------------------------------------------------------------
(ROOT / 'results').mkdir(exist_ok=True)
tables = []
for seed in SEEDS:
    print(f'training the library PPO, seed {seed} ...', flush=True)
    model = PPO('MlpPolicy', make_vec_env(SupplyChain, n_envs=COPIES, seed=seed), seed=seed,
                n_steps=DAYS, batch_size=4 * DAYS, n_epochs=4, learning_rate=1e-3, gamma=0.99,
                policy_kwargs={'log_std_init': -1.6}, device='cpu', verbose=0)
    keep = KeepBest()
    model.learn(total_timesteps=ITERATIONS * COPIES * DAYS, callback=keep)   # same days as ours
    keep.rollouts = ITERATIONS
    keep.check()                                        # the final policy
    model.policy.load_state_dict(keep.best[2])
    print(f'  kept iteration {keep.best[1]} (calibration cost/day {keep.best[0]:.4f})', flush=True)
    model.save(ROOT / 'results' / f'sb3_ppo_seed{seed}')
    table = evaluate(sb3_rule(model))
    table.insert(0, 'seed', seed)
    table.insert(1, 'kept_iteration', keep.best[1])
    tables.append(table)

per_seed = pd.concat(tables)
per_seed.to_csv(ROOT / 'results' / 'sb3_seeds.csv', index=False)
sb3 = per_seed.drop(columns=['seed', 'kept_iteration']).groupby('sku', as_index=False).mean()
sb3['cost_per_day_std'] = per_seed.groupby('sku')['cost_per_day'].std().to_numpy()
sb3.insert(0, 'method', 'PPO (Stable-Baselines3)')
tables = [sb3]

# ---- classical rules: textbook and tuned (tuned per SKU) ---------------------
for key, (name, factory, _) in RULES.items():
    table = evaluate(factory())
    table.insert(0, 'method', f'{name}, textbook')
    tables.append(table)

    table = pd.concat([evaluate(factory(p['s_mult'], p['Q_mult']), skus=[sku])
                       for sku, p in tuned[key].items()])
    table.insert(0, 'method', f'{name}, tuned')
    tables.append(table)

table = pd.concat(tables)
table.to_csv(ROOT / 'results' / 'others.csv', index=False)
print(table.round(3).to_string(index=False))

# ---- smoothing trade-off (management view) -----------------------------------
rows = []
for alpha in [1.0, 0.75, 0.5, 0.25, 0.0]:
    for sku, p in tuned['echelon_sS'].items():
        t = evaluate(echelon_rule(p['s_mult'], p['Q_mult'], [alpha] * 3), skus=[sku])
        t.insert(0, 'alpha', alpha)
        rows.append(t)
tradeoff = pd.concat(rows)
tradeoff.to_csv(ROOT / 'results' / 'alpha_tradeoff.csv', index=False)
print('\nSmoothing trade-off, tuned echelon rule')
print(tradeoff[['alpha', 'sku', 'cost_per_day', 'fill_rate', 'bullwhip_store',
                'bullwhip_warehouse', 'bullwhip_factory']].round(3).to_string(index=False))
"""Step 3: learn with our algorithm (Echelon-HAPPO, several seeds), then evaluate.

Runs the seeds in parallel (one per CPU core).
"""
import json
from multiprocessing import Pool

import pandas as pd
import torch

from environment import ROOT, calibration_score, evaluate
from algorithm import EchelonHAPPO

SEEDS = [0, 1, 2]
WORKERS = 2
TOTAL_TIMESTEPS = 200 * 16 * 180          # same budget as the library PPO in baseline.py


def run_one(seed, config=None, tag='ours'):
    """Train one seed, keep the best calibration checkpoint, evaluate on EVAL_SPLIT."""
    torch.set_num_threads(1)                             # fastest for small networks
    config = config or {}
    model = EchelonHAPPO(seed=seed, **config)
    model.learn(total_timesteps=TOTAL_TIMESTEPS, eval_fn=lambda m: calibration_score(m.predict_orders))
    model.save(ROOT / 'results' / f'{tag}_seed{seed}.pt')
    table = evaluate(model.predict_orders)
    table.insert(0, 'seed', seed)
    table.insert(1, 'kept_iteration', model.best_iteration)
    table.insert(2, 'calibration_score', min(s for _, s in model.history))
    return table, model.history


def summarise(per_seed, method):
    table = per_seed.drop(columns=['seed', 'kept_iteration', 'calibration_score']).groupby('sku', as_index=False).mean()
    table['cost_per_day_std'] = per_seed.groupby('sku')['cost_per_day'].std().to_numpy()
    table.insert(0, 'method', method)
    return table


if __name__ == '__main__':
    (ROOT / 'results').mkdir(exist_ok=True)
    with Pool(WORKERS) as pool:
        runs = pool.map(run_one, SEEDS)
    per_seed = pd.concat([t for t, _ in runs])
    per_seed.to_csv(ROOT / 'results' / 'ours_seeds.csv', index=False)
    curves = {seed: h for seed, (_, h) in zip(SEEDS, runs)}
    (ROOT / 'results' / 'ours_learning_curves.json').write_text(json.dumps(curves))

    table = summarise(per_seed, EchelonHAPPO.name)
    table.to_csv(ROOT / 'results' / 'ours.csv', index=False)
    print(per_seed.round(4).to_string(index=False))
    print(table.round(3).to_string(index=False))
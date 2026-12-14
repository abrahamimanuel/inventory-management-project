"""Step 2b: tune the classical rules on the CALIBRATION data (same data the RL learns from).

Run after prepare_data.py and before train.py:
    python src/tune_classical.py
Writes results/classical_params.json, which baseline.py evaluates and which
environment.py uses as the RL anchor (ANCHOR = 'tuned').
"""
import json

import numpy as np

from classical import RULES, tune
from environment import ROOT, SKUS, simulate

TUNE_SEEDS = range(100, 105)       # different lead-time draws from the evaluation seeds 0-9


def calibration_cost(sku):
    def cost(rule):
        runs = simulate(rule, 'Calibration', sku, TUNE_SEEDS, anchor='textbook')
        return float(np.mean([r['cost_per_day'] for r in runs]))
    return cost


params = {}
for key, (name, factory, which) in RULES.items():
    params[key] = {}
    for sku in SKUS:
        cost = calibration_cost(sku)
        textbook = cost(factory())
        result = tune(factory, which, cost)
        params[key][sku] = result
        print(f'{name:20s} {sku}  calibration cost/day  textbook {textbook:8.3f}'
              f'  ->  tuned {result["calibration_cost"]:8.3f}   '
              f's x {np.round(result["s_mult"], 2)}  Q x {np.round(result["Q_mult"], 2)}',
              flush=True)

(ROOT / 'results').mkdir(exist_ok=True)
(ROOT / 'results' / 'classical_params.json').write_text(json.dumps(params, indent=2))
print('saved', ROOT / 'results' / 'classical_params.json')
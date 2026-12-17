"""Train Echelon-HAPPO on our simulator, using the method's original code.

The files in other_models/Lars Model/src are loaded unchanged; the module name `environment`
they import points to src.teammates.lars_env (our simulator behind the original interface).

Steps, per product (INV_SKU):
  --tune      tune the echelon (s,S) anchor rule with the original coordinate search on the
              calibration period (tune_classical.py, echelon rule only)  -> results/<SKU>/lars_anchor_params.json
  --seed N    train one seed with the original settings (200 iterations x 16 copies x 180 days),
              keep the best calibration checkpoint               -> models/<SKU>/team_lars_seedN/

Never reads the validation or test split.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time

import numpy as np
import torch

from src.teammates import lars_env
from src.utils import MODELS, ROOT, SKU

LARS_SRC = ROOT / "other_models" / "Lars Model" / "src"
TOTAL_TIMESTEPS = 200 * 16 * 180          # original budget (train.py)
TUNE_SEEDS = range(100, 105)              # original tuning seeds (tune_classical.py)


def load_lars(name: str):
    """Import one of the original source files, with `environment` = our adapter."""
    sys.modules["environment"] = lars_env
    spec = importlib.util.spec_from_file_location(f"lars_{name}", LARS_SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tune_anchor():
    classical = load_lars("classical")
    name, factory, which = classical.RULES["echelon_sS"]

    def cost(rule):
        runs = lars_env.simulate(rule, "Calibration", SKU, TUNE_SEEDS, anchor="textbook")
        return float(np.mean([r["cost_per_day"] for r in runs]))

    t0 = time.time()
    textbook = cost(factory())
    result = classical.tune(factory, which, cost)
    print(f"{name} {SKU}: calibration cost/day textbook {textbook:.3f} -> tuned {result['calibration_cost']:.3f}  "
          f"s x {np.round(result['s_mult'], 2)}  Q x {np.round(result['Q_mult'], 2)}  ({time.time() - t0:.0f}s)")
    out = {"echelon_sS": result, "textbook_calibration_cost": textbook}
    lars_env.anchor_file(SKU).write_text(json.dumps(out, indent=2))


def train(seed: int):
    torch.set_num_threads(1)
    algorithm = load_lars("algorithm")
    out = MODELS / f"team_lars_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = algorithm.EchelonHAPPO(seed=seed)
    model.learn(total_timesteps=TOTAL_TIMESTEPS,
                eval_fn=lambda m: lars_env.calibration_score(m.predict_orders))
    model.save(out / "model.pt")
    (out / "history.json").write_text(json.dumps(
        {"history": model.history, "kept_iteration": model.best_iteration,
         "minutes": (time.time() - t0) / 60, "config": {k: v for k, v in model.config.items() if k != "seed"}},
        indent=2))
    print(f"done: kept iteration {model.best_iteration}, {(time.time() - t0) / 60:.1f} min -> {out}")


def load_model(path):
    """The original EchelonHAPPO.load (rebuilds the actors and the noise level)."""
    return load_lars("algorithm").EchelonHAPPO.load(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    if args.tune:
        tune_anchor()
    if args.seed is not None:
        train(args.seed)


if __name__ == "__main__":
    main()

# Multi-Agent RL for a Three-Echelon Supply Chain

We train three agents (store, warehouse, factory) to decide when and how much to order,
using real Walmart sales data. Goal: lower total supply chain cost (holding + backlog +
ordering) and measure the bullwhip effect.

Our algorithm, **Echelon-HAPPO**, starts from the best classical rule (a tuned echelon
(s,S) policy) and learns corrections to it. We compare it with:
- PPO from the Stable-Baselines3 library
- classical rules: (s,Q), base-stock and echelon (s,S), with textbook and with tuned values

A short explanation of the algorithm is in `report/algo.pdf`.

## Dataset

We use the **M5 Forecasting** dataset (Walmart). Download it here:
https://zenodo.org/records/10203108

Only 3 files are needed. Put them in `data/raw/`:

```
data/raw/calendar.csv
data/raw/sales_train_evaluation.csv
data/raw/sell_prices.csv
```

## Installation

Python 3.10 or newer.

```
pip install numpy pandas matplotlib torch gymnasium stable-baselines3
```

## How to run

From the project folder:

```
python main.py
```

This runs all steps in order (about 15 minutes on a normal laptop CPU):

| Step | Script | What it does |
|---|---|---|
| 1 | `src/prepare_data.py` | picks the store and 3 products, splits the data by time |
| 2 | `src/tune_classical.py` | tunes the classical rules on the training data |
| 3 | `src/train.py` | trains Echelon-HAPPO (3 seeds) |
| 4 | `src/baseline.py` | trains the library PPO and evaluates the classical rules |
| 5 | `src/compare.py` | prints and saves the comparison of all methods |

Options:

```
python main.py --ablation      # also run the ablation study (+20 min)
python main.py --from train    # start at a later step (earlier results must exist)
```

All results are saved in `results/` (main table: `results/comparison.csv`).

## Good to know

- The data is split by time: calibration (70%, for training), validation (15%) and
  testing (15%). Results are reported on **validation**. For the final report, set
  `EVAL_SPLIT = 'Testing'` in `src/environment.py` and run once.
- M5 has no costs or lead times. Our assumptions (holding cost, backlog penalty, fixed
  order cost, random lead times of 1–3 days) are at the top of `src/environment.py`.
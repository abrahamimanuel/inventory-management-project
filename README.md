# Multi-Echelon Inventory Replenishment with Reinforcement Learning

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://inventory-management-project-ftvidtqhyulknjgmuiyae6.streamlit.app/)

> **Live demo:** https://inventory-management-project-ftvidtqhyulknjgmuiyae6.streamlit.app/
>
> Runs in the browser with nothing to install. If the app has been idle, click the wake-up button
> and wait about a minute.

## Getting the data

All experiments use the **M5 Forecasting Accuracy** dataset: daily unit sales of Walmart products
in 10 US stores, January 2011 to May 2016 (Makridakis et al., 2022; licence CC BY 4.0). We use
three products of store **CA_3**: FOODS_3_097, HOUSEHOLD_1_439 and HOUSEHOLD_1_056.

**Option 1: automatic download (recommended).** After the setup below, run:

```bash
python -m src.data.download
```

This downloads the M5 zip (48 MB, no account needed) from the Zenodo mirror, checks its MD5
checksum, and unpacks the three files we use into `data/raw/m5/`:
`sales_train_evaluation.csv` (daily sales), `calendar.csv` (dates, events, SNAP days) and
`sell_prices.csv` (weekly prices).

**Option 2: manual download.** Get the same files from either source and put them in `data/raw/m5/`:

- Zenodo mirror: https://zenodo.org/records/12636070 (file `m5-forecasting-accuracy.zip`, unzip it)
- Kaggle competition page: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
  (needs a Kaggle account and accepting the competition rules)

**What is already in this repository.** The raw M5 files are not committed (the three we use are about
310 MB unpacked). The data the experiments read is small and is included, so every experiment, the
notebook and the dashboard run without downloading anything:

| Folder | Contents | How it was made from the raw M5 files |
|---|---|---|
| `new_dataset/` | The three selected products, one row per day with the calibration / validation / test label (`final_filtered_dataset.csv`), plus the store ranking and ADI / CV² tables used to choose them | `other_models/Lars Model/src/prepare_data.py` (store with the highest revenue, then the most typical Smooth, Erratic and Intermittent product by ADI and CV² on the calibration period) |
| `data/processed/` | One file per product: daily demand with weekday, month, event and SNAP flags | `src/data/m5_loader.py`, which joins `new_dataset/` with the M5 calendar |

To rebuild them from the raw data, download it first (Option 1 or 2). Then:

- `data/processed/`: delete the folder and run any experiment; the loader recreates the files.
- `new_dataset/`: copy the three raw CSV files into `other_models/Lars Model/data/raw/` and run
  `python "other_models/Lars Model/src/prepare_data.py"`. It writes these files to
  `other_models/Lars Model/data/processed/`.

The sales values in both folders are identical to the raw M5 sales. See [Data](#data) below for how
the products were selected and for the train / validation / test dates.

**AI in Industrial Management, Group Project, Option 3**

A 3-tier supply chain (Factory → Warehouse → Retailer) faces real Walmart daily demand
(M5 dataset) and **stochastic supplier lead times**. We compare a PPO reinforcement
learning agent against tuned classical policies (base-stock, (s, Q), (s, S)) on
**total supply chain cost** (holding + backlog + ordering) and the **bullwhip ratio**
Var(orders) / Var(demand) at each tier. The whole study runs for three products with
different demand patterns:

| Product | M5 item (store CA_3) | Demand class | Mean units/day (calibration) | PPO test cost vs best tuned rule |
|---|---|---|---|---|
| SKU_1 | FOODS_3_097 | Smooth | 3.6 | −10.4% |
| SKU_2 | HOUSEHOLD_1_439 | Erratic | 10.4 | −42.9% (test demand fell 42%) |
| SKU_3 | HOUSEHOLD_1_056 | Intermittent | 0.8 | −5.9% |

## Setup

Requires Python 3.11 or 3.12 (PyTorch and Stable-Baselines3 wheels).

```bash
python -m venv .venv            # or: uv venv --python 3.12 .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

### Quick start (about a minute, after setup)

The trained models (`models/SKU_*/*/best_model.zip`) and the three product series
(`data/processed/`) are included, so these run straight away:

```bash
python -m pytest -q tests                      # 19 passed
# validation check for SKU_1: PPO 10,865 vs (s, S) 12,865 cost units
set INV_SKU=SKU_1                              # Linux/macOS: export INV_SKU=SKU_1
python -m src.eval.evaluate --split val --tags abl_oul --out-prefix check
streamlit run app/streamlit_app.py             # interactive demo in the browser (pick the product in the sidebar)
```

### Notebook version (optional)

If a notebook is easier to follow, [notebooks/Inventory_Management_Workflow.ipynb](notebooks/Inventory_Management_Workflow.ipynb)
walks through the whole study in one file: data and product selection, the simulator, the classical
rules, training and model selection, the test results, the stress tests and the members' original
experiments, with the code behind each step. Its saved outputs can be read on GitHub without running
anything. To run it yourself, install Jupyter (`pip install jupyter`, or use VS Code with the Python
extension) and run all cells from anywhere inside the repository.

The notebook only reads the saved results and models and shows them; it does not train or evaluate
anything. **We recommend the main code above** (`python -m src.run_all`, the scripts in `src/` and
the dashboard) for reproducing or checking the results, because that is what produced every number
in the report.

### Put the dashboard online (free)

Our copy is already online at
https://inventory-management-project-ftvidtqhyulknjgmuiyae6.streamlit.app/. To host your own, use
[Streamlit Community Cloud](https://share.streamlit.io), which is free:

1. Push this repository to GitHub (public, or private if only invited people should see it).
2. Sign in at share.streamlit.io with GitHub and click **Create app**. Choose the repository, the
   branch, and `app/streamlit_app.py` as the main file.
3. Under **Advanced settings**, pick **Python 3.12** (the version the models were trained with),
   then deploy. The first start installs the packages and takes a few minutes.

The server installs [app/requirements.txt](app/requirements.txt), not the root one: it lists only what
the dashboard needs and takes PyTorch from its CPU-only index, because the default Linux build
bundles several GB of GPU libraries. On the free tier the app sleeps after about 12 hours without
visitors; the next visitor wakes it with one click. For a private app, add viewers by email under
the app's **Share** settings.

Every script works on one product at a time. The product is chosen by the `INV_SKU`
environment variable (`SKU_1`, `SKU_2` or `SKU_3`; default `data.sku` in `configs/default.yaml`).
`src.run_all` sets it for you.

### Data

The three demand series come from `new_dataset/`: store **CA_3** (the M5 store with the highest
revenue in the calibration period), with each of its products classified by ADI and CV² of nonzero
sales (Syntetos-Boylan) on the calibration period only. The most typical product of the Smooth,
Erratic and Intermittent classes was selected (`new_dataset/selected_sku_parameters.csv`). The
series are identical to the raw M5 sales.

Calendar features (weekday, events, SNAP days) come from the M5 calendar, which is **downloaded
automatically** the first time it is needed (48 MB zip from the Zenodo mirror, checked against its
MD5 checksum, unpacked to `data/raw/m5/`). To fetch it up front:

```bash
python -m src.data.download
```

Training, evaluation and the demo use the cached series in `data/processed/` and do not need the
raw files. If the download is blocked, get the data by hand from https://zenodo.org/records/12636070
or https://www.kaggle.com/competitions/m5-forecasting-accuracy/data and put `calendar.csv`,
`sales_train_evaluation.csv` and `sell_prices.csv` in `data/raw/m5/`.

**Known data issue.** Some zero-sales runs are far too long to be chance (up to 72 days for SKU_2 and
95 days for SKU_3, all in the calibration period), most likely empty shelves. The data are used as
recorded; `results/eda_stockout_gaps.csv` lists the runs and the report discusses the effect.

### Teammates' methods

Three teammates built their own projects (`other_models/`), each with its own simulator, costs and
lead times, so their numbers could not be compared with ours directly. Their methods were retrained
or re-tuned on **our** simulator (same products, costs, lead times, data split) and scored with **our** metrics:
the full period, the same 30 lead-time draws, total cost in our cost units, and the change against
the best tuned classical rule.

- **Anh: PPO (raw quantity).** PPO that outputs order quantities, with the settings of Geevers et al.
  (2024): 64-64 tanh networks, Glorot init, learning rate 1e-4, 256-step rollouts, 128-day training
  windows, no gradient clipping, best checkpoint on validation. His simulator had two tiers and one
  agent for all three products; here it controls our three tiers, one model per product.
- **Lars: Echelon-HAPPO.** Three agents (HAPPO) that learn corrections to a tuned echelon (s, S) rule.
  His code in `other_models/Lars Model/src` runs unchanged on top of an adapter
  ([src/teammates/lars_env.py](src/teammates/lars_env.py)); his anchor rule is re-tuned with his own
  search on our calibration period. **Lars: echelon (s, S) rule** is that anchor rule on its own.
- **Intan: (s, Q) rule and (s, S) rule.** From `other_models/Rule_Based_Inventory_Policies` (her notebook;
  its first half repeats the product selection behind `new_dataset/`). Textbook reorder points for a 95% cycle service level and EOQ batches
  from calibration demand, then a search over 51 batch and safety-stock multipliers on validation that
  picks the **lowest factory bullwhip** among settings serving at least 95% of demand on the day
  ([src/teammates/rule_based.py](src/teammates/rule_based.py)). Our costs and lead times replace the
  notebook's, and the search averages 5 lead-time draws instead of one. It is tuned on validation, so
  only its test scores are out-of-sample.

Test cost vs the best tuned classical rule (mean of 3 training seeds; `results/report_team_comparison.csv`):

| Product | PPO (ours) | MARL + comm (ours) | Anh: PPO | Lars: Echelon-HAPPO | Lars: echelon (s, S) rule | Intan: (s, Q) rule | Intan: (s, S) rule |
|---|---|---|---|---|---|---|---|
| SKU_1 Smooth | −10.4% | −7.6% | −0.5% (seeds −3.5 to +5.4) | −8.0% | −1.9% | +157.6% | +45.7% |
| SKU_2 Erratic | −42.9% | −43.8% | +38.6% (one seed +201%) | −29.0% | −21.8% | −28.4% | −2.8% |
| SKU_3 Intermittent | −5.9% | +6.2% | +500% (seeds +9 to +1366) | −10.3% | −8.8% | +288.7% | −0.4% |

Anh's PPO is unstable from seed to seed, as in his own runs: three of its nine models failed badly (+125% to +1366%). Lars's
echelon rule is a stronger classical baseline than our three rules on every product.
Intan's (s, Q) rule orders at most one batch a day, so after a demand peak the store catches up
slowly. On our simulator no setting in her search serves 95% of demand on the day (best: 83%, 68% and
90% on validation), so the textbook setting is kept. Two things that differ from her setup: our costs make
the textbook batch at the store 1.1 to 1.2 days of demand (2.0 to 7.4 days with her costs), and our
stages order at the start of the day, before seeing that day's demand. Giving it her lead times (1 to 3
days everywhere) does not help. On SKU_2 it scores well on test, but still serves only 78% of demand on
the day; test demand there is 42% lower than in calibration. Intan's (s, S) rule meets its fill target by
holding more stock, which costs up to 46% more than our tuned rules.

## Run everything from start to finish

One command runs the whole study in the right order:

```bash
python -m src.run_all --list                        # preview every step and whether it is done
python -m src.run_all --overwrite --parallel 16     # full reproduction from scratch, all three products
python -m src.run_all --sku SKU_2 --parallel 8      # one product only
```

Per-product outputs go to `results/<SKU>/`, `models/<SKU>/` and `figures/<SKU>/`. The `data` and
`report` stages are shared: they compare or combine the products and write to the top-level
`results/` and `figures/`. In the table and the step list below, `results/` means `results/<SKU>/`
(and likewise for `models/` and `figures/`) unless the stage is shared.

The steps, in order:

| Stage | What it does | Main outputs |
|---|---|---|
| `data` (shared) | downloads the M5 calendar (automatic), exploratory analysis of the three products | `data/raw/m5/`, `figures/eda_*.png`, `results/eda_split_stats.csv`, `results/eda_stockout_gaps.csv` |
| `baselines` | tunes base-stock, (s, Q), (s, S) with Optuna on the calibration period (default, robust, 4 cost ratios) | `results/baseline_params_*.json` |
| `train` | PPO with order-up-to and (s, S) actions (3 seeds each), plus the quantity and bullwhip-penalty ablations | `models/ppo_{abl_oul,main,abl_qty,abl_bw}_seed*/` |
| `select` | picks the main action design on **validation** cost | `results/selected_model.json` |
| `variants` | robust PPO, cost-sweep PPO, multi-agent PPO (plain, lower learning rate, 3 attention-communication variants) | `models/ppo_{robust,b*,marl*}_seed*/` |
| `validation` | picks the communication variant and runs the matched learning-rate control, **validation only** | `results/selected_comm.json`, `results/val_*.csv` |
| `team` | the teammates' methods retrained on our simulator: Anh's PPO and Lars's Echelon-HAPPO (3 seeds each) | `models/ppo_team_anh_seed*/`, `models/team_lars_seed*/` |
| `test` | the one-time evaluation on the held-out test period: headline, stress tests, cost sweep, ablation, multi-agent, attention, team comparison | `results/test_*.csv`, `results/sensitivity_*.csv`, `results/team_*.csv`, `figures/test_*.png` |
| `report` (shared) | cross-product figures, then the PDF (if [tectonic](https://tectonic-typesetting.github.io) is installed) and the Word file (if [pandoc](https://pandoc.org) is installed) | `figures/report_cost_index.png`, `figures/report_training_curves.png`, `report/group5_report.pdf`, `report/group5_report.docx` |

### What it runs, step by step

Jobs 3 to 68 run once per product (198 jobs), jobs 1, 2 and 69 to 73 once in total. Each one is a
script in this repo started as `python -m <module> <options>`. Jobs inside the `baselines`, `train`,
`variants` and `team` stages run side by side. In the other stages each product's jobs run one after the
other, because each reads the output of the jobs before it, and the three products run side by side.
`python -m src.run_all --list` prints the exact command line of each job.

**Stage 1: `data`**

- **1.** [src/data/download.py](src/data/download.py) downloads the M5 zip from Zenodo, checks its MD5
  checksum and unpacks `calendar.csv`, `sales_train_evaluation.csv` and `sell_prices.csv` into `data/raw/m5/`.
- **2.** [src/data/eda.py](src/data/eda.py) computes the demand statistics per product and split, finds
  zero-sales runs too long to be chance, and draws the Chapter 2 figures. Writes
  `results/eda_split_stats.csv`, `results/eda_stockout_gaps.csv`, `figures/eda_timeseries.png`,
  `figures/eda_panel.png`, `figures/eda_adi_cv2.png`.

**Stage 2: `baselines`** (6 runs of [src/baselines/tune_baselines.py](src/baselines/tune_baselines.py), plus Lars's anchor rule and Intan's rules)

- **3.** `--tag default` tunes base-stock, (s, Q) and (s, S) on the calibration period (300 Optuna trials each).
  Writes `results/baseline_params_default.json` and `results/baseline_val_default.csv`.
- **4.** `--tag robust` does the same with randomised lead times and supplier disruptions.
  Writes `results/baseline_params_robust.json`.
- **5 to 8.** `--tag b2`, `b5`, `b20`, `b50` do the same with a retailer stock-out penalty of 2, 5, 20 and 50
  times the holding cost (200 trials each). Write `results/baseline_params_b{2,5,20,50}.json`.
- **9.** [src/teammates/lars_train.py](src/teammates/lars_train.py) `--tune` tunes Lars's echelon (s, S) rule
  (the anchor of his Echelon-HAPPO) with his own coordinate search on the calibration period.
  Writes `results/lars_anchor_params.json`.
- **10.** [src/teammates/rule_based.py](src/teammates/rule_based.py) re-tunes Intan's (s, Q)
  and (s, S) rules on our simulator with the notebook's own search (lowest factory bullwhip with at least 95% fill,
  on validation). Writes `results/rule_based_params.json` and `results/rule_based_tuning.csv`.

**Stage 3: `train`** (8 runs of [src/rl/train_ppo.py](src/rl/train_ppo.py))

Every training run writes a folder `models/ppo_<tag>_seed<n>/` with `best_model.zip` (the checkpoint
with the lowest validation cost), `val_curve.csv` (validation cost every 100k steps) and `args.json`.

- **11 to 13.** `--tag abl_oul`, seeds 0, 1, 2: PPO with the order-up-to action, 2M steps.
- **14 to 16.** `--tag main`, seeds 0, 1, 2: PPO with the (s, S) action, 3M steps.
- **17.** `--tag abl_qty`: PPO ordering raw quantities (ablation), 2M steps.
- **18.** `--tag abl_bw`: PPO with the (s, S) action plus a bullwhip penalty of 0.01 (ablation), 2M steps.

**Stage 4: `select`**

- **19.** [src/eval/select_model.py](src/eval/select_model.py) scores `main` and `abl_oul` on the validation
  period (30 lead-time draws per model) and keeps the cheaper design. Writes
  `results/selected_model.json` (it picks `abl_oul` for all three products) and `results/model_selection_val.csv`.
  Later jobs refer to the chosen design as `@main`.

**Stage 5: `variants`** (22 runs of [src/rl/train_ppo.py](src/rl/train_ppo.py), all with the order-up-to action)

- **20 to 22.** `--tag robust`, seeds 0, 1, 2: trained under randomised lead times and disruptions, and it also
  observes recent lead times, 3M steps.
- **23 to 26.** `--tag b2`, `b5`, `b20`, `b50`, seed 0: one PPO per stock-out penalty for the cost sweep, 2M steps.
- **27 to 29.** `--tag marl`, seeds 0, 1, 2: multi-agent PPO, one agent per tier that sees only local information.
- **30 to 32.** `--tag marl_lr`: the same with a lower learning rate that decays (1e-4 to 1e-5), used as a control.
- **33 to 35.** `--tag marl_comm`: multi-agent PPO whose agents exchange 64-number messages through attention.
- **36 to 41.** `--tag marl_comm_lr` and `--tag marl_comm_s16`: communication with the decaying learning rate,
  with 64-number and 16-number messages.

**Stage 6: `validation`** (validation period only; the test period is not touched)

- **42.** [src/eval/evaluate.py](src/eval/evaluate.py) `--out-prefix val_comm_all` scores PPO, MARL and the
  three communication variants. Writes `results/val_comm_all_summary.csv` and `results/val_comm_all_kpis_raw.csv`.
- **43.** [src/eval/select_comm.py](src/eval/select_comm.py) keeps the cheapest communication variant. Writes
  `results/selected_comm.json` (`marl_comm_lr` for SKU_1 and SKU_2, `marl_comm` for SKU_3) and
  `results/comm_selection_val.csv`. Later jobs refer to it as `@comm`.
- **44.** [src/eval/evaluate.py](src/eval/evaluate.py) `--out-prefix val_comm` compares PPO, MARL and the chosen
  variant. Writes `results/val_comm_summary.csv`.
- **45.** [src/eval/marl_compare.py](src/eval/marl_compare.py) `--prefix val_comm` splits PPO's cost advantage
  into "learning" and "information sharing". Writes `results/val_comm_marl_compare.csv`.
- **46.** [src/eval/attention_map.py](src/eval/attention_map.py) `--split val` measures which tier each agent
  listens to. Writes `results/val_attention.csv`.
- **47.** [src/eval/evaluate.py](src/eval/evaluate.py) `--out-prefix val_control` adds plain MARL with the
  decaying learning rate, for a like-for-like comparison. Writes `results/val_control_summary.csv`.
- **48.** [src/eval/comm_2x2.py](src/eval/comm_2x2.py) builds the communication by learning-rate table.
  Writes `results/val_comm_2x2.csv`.

**Stage 7: `team`** (the two teammates' methods, retrained on our simulator; see "Teammates' methods" above)

- **49 to 51.** [src/rl/train_ppo.py](src/rl/train_ppo.py) `--tag team_anh`, seeds 0, 1, 2: Anh's PPO setup
  (raw order quantities, Geevers et al. 2024 settings), 384k steps. Writes `models/ppo_team_anh_seed<n>/`.
- **52 to 54.** [src/teammates/lars_train.py](src/teammates/lars_train.py) `--seed 0, 1, 2`: Lars's
  Echelon-HAPPO with his own code and budget (200 iterations). Writes `models/team_lars_seed<n>/model.pt`
  and `history.json`.

**Stage 8: `test`** (the one-time evaluation on the held-out test period)

- **55.** [src/eval/evaluate.py](src/eval/evaluate.py) `--split test --extra-baseline-tags robust`: headline
  comparison of all baselines, PPO and robust PPO. Writes `results/test_summary.csv`.
- **56.** [src/eval/sensitivity.py](src/eval/sensitivity.py): stress tests (lead-time variance, disruptions,
  demand shocks, and the next study product as an unseen product). Writes `results/sensitivity_test.csv`.
- **57.** [src/eval/cost_sweep.py](src/eval/cost_sweep.py) `--stage eval`: every policy at each stock-out
  penalty. Writes `results/cost_sweep_test.csv`.
- **58.** [src/eval/evaluate.py](src/eval/evaluate.py) `--out-prefix ablation_test`: the four PPO action
  designs. Writes `results/ablation_test_summary.csv`.
- **59.** [src/eval/evaluate.py](src/eval/evaluate.py) `--tags @main robust marl`: rewrites
  `results/test_summary.csv` with the MARL row added.
- **60.** [src/eval/sensitivity.py](src/eval/sensitivity.py) with the same tags: rewrites
  `results/sensitivity_test.csv` with MARL added.
- **61.** [src/eval/marl_compare.py](src/eval/marl_compare.py): learning vs information sharing on test.
  Writes `results/test_marl_compare.csv`.
- **62.** [src/eval/evaluate.py](src/eval/evaluate.py) `--out-prefix test_comm`: PPO, MARL and MARL with
  communication. Writes `results/test_comm_summary.csv`.
- **63.** [src/eval/marl_compare.py](src/eval/marl_compare.py) `--prefix test_comm`. Writes `results/test_comm_marl_compare.csv`.
- **64.** [src/eval/attention_map.py](src/eval/attention_map.py) `--split test`. Writes `results/test_attention.csv`.
- **65.** [src/eval/sensitivity.py](src/eval/sensitivity.py) `--out-prefix sensitivity_comm`: stress tests
  with communication. Writes `results/sensitivity_comm_test.csv`.
- **66 and 67.** [src/teammates/evaluate_team.py](src/teammates/evaluate_team.py) `--split val` and
  `--split test`: our classical rules, PPO and MARL with communication, Anh's PPO, Lars's Echelon-HAPPO,
  his anchor rule and Intan's (s, Q) and (s, S) rules, all on the same 30 lead-time draws. Writes `results/team_{val,test}_summary.csv`,
  `results/team_{val,test}_seeds.csv` (one row per training seed) and `results/team_{val,test}_kpis_raw.csv`.
- **68.** [src/teammates/stress_team.py](src/teammates/stress_team.py): every method (ours and the teammates')
  in the nine fixed stress scenarios of job 56, on 20 lead-time draws, against the cheapest of our three
  classical rules in each scenario. Writes `results/team_stress_test.csv` and `results/team_stress_test_seeds.csv`.

The evaluation scripts also draw their charts into `figures/` (same name as the CSV, ending in `.png`).

**Stage 9: `report`**

- **69.** [src/eval/report_figure.py](src/eval/report_figure.py) draws the cross-product figures: test cost
  per product indexed to the best tuned rule, and validation cost during training. Writes
  `figures/report_cost_index.png`, `figures/report_training_curves.png` and `results/report_cross_product.csv`.
- **70.** [src/teammates/evaluate_team.py](src/teammates/evaluate_team.py) `--combine` puts the team
  comparison of the three products in one table. Writes `results/report_team_comparison.csv` (test) and
  `results/report_team_comparison_val.csv`.
- **71.** [src/teammates/stress_team.py](src/teammates/stress_team.py) `--combine` puts the stress results of
  the three products in one table. Writes `results/report_team_stress.csv`.
- **72.** `tectonic -X compile group5_report.tex`, run inside `report/`, builds `report/group5_report.pdf` (skipped if tectonic is not installed).
- **73.** [report/build_docx.py](report/build_docx.py) builds `report/group5_report.docx` from the same LaTeX source
  (skipped if pandoc is not installed).

**Time.** About 49 CPU-hours in total, almost all of it PPO training (30 to 90 minutes per model on
one core, 90 models). The shipped results took 6.1 hours with `--parallel 16` on a 20-core machine.
The `team` stage adds 18 models and about 3.3 CPU-hours (20 minutes with `--parallel 16`).
Jobs run at below-normal priority on the CPU (no GPU needed), so the computer stays usable.
Each job writes its output to `results/<SKU>/logs/<job>.log` (shared jobs: `results/logs/`).

**Shipped results are protected.** A job is skipped when its outputs already exist, so running
`python -m src.run_all` in this repo does nothing: every model and result is already included.
`--overwrite` reruns the jobs anyway and replaces those files. Some useful variations:

```bash
python -m src.run_all --stages validation test report --overwrite --parallel 3   # re-evaluate the shipped models (about 1 hour)
python -m src.run_all --from variants --overwrite                   # redo one stage and everything after it
python -m src.run_all                                               # after an interruption: resumes where it stopped
```

A training job only counts as done when its validation curve reached the full number of steps, so
an interrupted training run starts again rather than being treated as finished. If a job fails, the
run stops and names the log file to check. Rerunning the same command continues from that point.

Re-evaluating the shipped models reproduces every cost, fill-rate and bullwhip number exactly. Only
the measured decision time per step (`decision_time_us`) changes slightly from run to run.

All settings (products, date splits, lead times, costs, capacities) live in `configs/default.yaml`.
`src/run_queue.py` holds the same jobs as smaller presets (e.g. `--preset marl`) for running one
group at a time.

## Project structure

```
configs/default.yaml        experiment settings (the three products, splits, costs, lead times)
new_dataset/                the selected products and their ADI / CV2 classification
src/utils.py                config loading, per-product folders (INV_SKU), splits, environment factory
src/data/download.py        automatic M5 download from Zenodo (checksum-verified)
src/data/m5_loader.py       daily demand series + M5 calendar features, time-based split
src/data/eda.py             Chapter 2 figures and statistics (all three products), stock-out gap check
src/env/multi_echelon_env.py  Gymnasium environment (3 echelons, stochastic lead times)
src/baselines/policies.py   Pass-through, base-stock, (s, Q), (s, S)
src/baselines/tune_baselines.py  simulation-optimisation of baseline parameters (Optuna)
src/rl/train_ppo.py         PPO training with validation-cost checkpointing
src/rl/marl.py              multi-agent policies: one actor per tier (local info), optional attention communication
src/eval/metrics.py         KPIs: cost breakdown, fill rate, bullwhip ratio
src/eval/evaluate.py        headline comparison on validation / test
src/eval/sensitivity.py     stress tests (lead-time variance, disruptions, demand shocks, unseen product)
src/eval/cost_sweep.py      backlog/holding cost-ratio sweep
src/eval/marl_compare.py    value of learning vs value of information sharing / communication
src/eval/select_comm.py     picks the communication variant on validation
src/eval/attention_map.py   who listens to whom in the communicating multi-agent policy
src/eval/comm_2x2.py        validation 2x2: communication x learning-rate schedule
src/eval/report_figure.py   cross-product report figures: cost index + training curves
src/teammates/lars_env.py   adapter: our simulator behind the interface of Lars's environment
src/teammates/lars_train.py runs Lars's own code (other_models/) on our simulator: anchor tuning, training
src/teammates/rule_based.py Intan's (s, Q) and (s, S) rules and her bullwhip-first tuning, on our simulator
src/teammates/stress_team.py  every method in the fixed stress scenarios
src/teammates/evaluate_team.py  team comparison on our metrics (val / test), cross-product table
other_models/               the three teammates' original projects (code, models, results), unchanged
src/run_all.py              the whole pipeline in one command, per product (resumable, skips finished jobs)
src/run_queue.py            low-priority job queue (CPU only), the same jobs in smaller presets
app/streamlit_app.py        interactive demo (choose the product in the sidebar): live run, average over N seeds, fixed stress tests
notebooks/                  optional walkthrough of the whole study in one notebook (reads saved results, no training)
tests/                      environment and multi-agent unit tests
```

## Data-leakage safeguards

- Time-ordered split: calibration 29 Jan 2011 to 17 Oct 2014 (1,358 days), validation 18 Oct 2014 to
  4 Aug 2015 (291 days), test 5 Aug 2015 to 22 May 2016 (292 days).
- Store ranking, product classification, baseline tuning and RL training use only the calibration
  period. Design and checkpoint selection use validation.
- Validation and test environments are normalised with the **calibration** mean demand of the product.










- The test split is used once, for the final comparison.

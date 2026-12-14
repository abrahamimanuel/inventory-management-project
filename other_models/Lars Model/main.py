"""Run the whole project in order.

    python main.py                  # every step except the ablation study
    python main.py --ablation       # also run the ablation study (~20 min)
    python main.py --from train     # start at a later step (earlier outputs must exist)

Lives in the project root; the steps are the scripts in src/.

Steps
  1. prepare_data    select store + 3 SKUs from M5          -> data/processed/
  2. tune_classical  tune (s,Q), base-stock, echelon (s,S)  -> results/classical_params.json
  3. train           Echelon-HAPPO, 3 seeds                 -> results/ours.csv
  3b. ablation       one part switched off at a time        -> results/ablation.csv
  4. baseline        library PPO + classical rules          -> results/others.csv
  5. compare         all methods side by side               -> results/comparison.csv

The evaluation split is set by EVAL_SPLIT in environment.py ('Validation' while
developing; switch to 'Testing' once, for the final report).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # project root (this file's folder)
SRC = ROOT / 'src'
STEPS = ['prepare_data', 'tune_classical', 'train', 'ablation', 'baseline', 'compare']

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--ablation', action='store_true', help='also run the ablation study')
parser.add_argument('--from', dest='start', choices=STEPS, default=STEPS[0],
                    help='first step to run')
args = parser.parse_args()

for step in STEPS[STEPS.index(args.start):]:
    if step == 'ablation' and not args.ablation:
        continue
    print(f'\n========== {step} ==========', flush=True)
    t = time.time()
    # each step runs as its own script, exactly as when started by hand
    result = subprocess.run([sys.executable, str(SRC / f'{step}.py')], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f'step "{step}" failed (exit code {result.returncode}); stopping.')
    print(f'---------- {step} done in {time.time() - t:.0f} s', flush=True)

print('\nAll steps finished. Results are in', ROOT / 'results')
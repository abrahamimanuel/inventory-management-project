"""Run the whole project from start to finish: data -> baselines -> training -> selection
(validation only) -> one-time test evaluation -> report figures and files.

Each job has a fixed list of output files, and a job whose outputs already exist is SKIPPED. So
  * the trained models and results shipped with the repo are never overwritten by accident,
  * an interrupted run resumes where it stopped (training jobs count as done only when their
    validation curve reached the full number of steps).
--overwrite reruns the jobs anyway; that is a full reproduction from scratch.

Jobs inside a training stage run in parallel at below-normal priority (CPU only, the
computer stays usable); evaluation stages run one job at a time because later jobs read
earlier outputs. Output of every job goes to results/<SKU>/logs/<job>.log (shared jobs:
results/logs/).

The study covers three products (configs/default.yaml, data.skus). Stages 2 to 8 run once per
product and write to results/<SKU>/, models/<SKU>/ and figures/<SKU>/. Stages 1 and 9 are
shared: the EDA compares the products, and the report combines them. With --sku all (the
default), the training jobs of all products share one pool of --parallel workers, and the
evaluation chains of different products run side by side (each chain stays in order).

The 9 stages and the scripts each one runs, in order (README.md, "What it runs, step by
step", explains every job and the files it writes):
  1 data        src/data/download.py, src/data/eda.py                      (shared)
  2 baselines   src/baselines/tune_baselines.py x 6 (default, robust, 4 cost ratios)
  3 train       src/rl/train_ppo.py x 8 (order-up-to and (s, S) designs, 2 ablations)
  4 select      src/eval/select_model.py (main design, validation only)
  5 variants    src/rl/train_ppo.py x 22 (robust, cost sweep, multi-agent, communication)
  6 validation  src/eval/evaluate.py, select_comm.py, marl_compare.py, attention_map.py, comm_2x2.py
  7 team        src/rl/train_ppo.py x 3 (Anh's PPO setup), src/teammates/lars_train.py x 3 (Lars's
                Echelon-HAPPO): the two teammates' methods retrained on our simulator
  8 test        src/eval/evaluate.py, sensitivity.py, cost_sweep.py, marl_compare.py, attention_map.py,
                src/teammates/evaluate_team.py
  9 report      src/eval/report_figure.py, tectonic (report/group5_report.pdf), report/build_docx.py  (shared)

Usage
  python -m src.run_all --list                     # every job, numbered, with its command and status
  python -m src.run_all                            # run whatever is not done yet, all products
  python -m src.run_all --sku SKU_2                # one product only
  python -m src.run_all --overwrite --parallel 12  # full reproduction (about 16 CPU-hours per product)
  python -m src.run_all --stages test report       # only some stages
  python -m src.run_all --from variants --overwrite  # redo everything from a stage onwards
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field

import pandas as pd

from src.utils import ROOT, load_config, sku_list

RAND = "env.randomize={lt_spread: [0.5, 2.5], disruption_prob: [0.0, 0.2]}"
SWEEP_RATIOS = [2, 5, 20, 50]
COMM_VARIANTS = ["marl_comm", "marl_comm_lr", "marl_comm_s16"]
COMM_TAGS = ["@main", "marl", "@comm"]  # @main / @comm = designs picked on validation (src.eval.evaluate)


@dataclass
class Job:
    name: str
    cmd: list[str]                      # arguments after "python"
    outputs: list[str] = field(default_factory=list)   # "path" or "path::text the file must contain"
    steps: int = 0                      # training jobs: done only when val_curve reaches this
    model_dir: str = ""
    minutes: float = 1.0                # rough single-core estimate, from our own runs
    cwd: str = ""                       # run inside this folder (default: project root)
    sku: str = ""                       # product this job belongs to ("" = shared job)

    @property
    def label(self) -> str:
        return f"{self.sku}/{self.name}" if self.sku else self.name

    def done(self) -> bool:
        if self.steps:
            curve = ROOT / self.model_dir / "val_curve.csv"
            if not (curve.exists() and (ROOT / self.model_dir / "best_model.zip").exists()):
                return False
            ts = pd.read_csv(curve)["timesteps"]
            return len(ts) > 0 and ts.iloc[-1] >= self.steps
        for out in self.outputs:
            path, _, must_contain = out.partition("::")
            p = ROOT / path
            if not p.exists() or (must_contain and must_contain not in p.read_text(encoding="utf-8", errors="ignore")):
                return False
        return True


def train(sku: str, tag: str, seed: int, steps: int, minutes: float, *extra: str) -> Job:
    return Job(f"ppo_{tag}_seed{seed}",
               ["-m", "src.rl.train_ppo", "--tag", tag, "--seed", str(seed), "--timesteps", str(steps), *extra],
               steps=steps, model_dir=f"models/{sku}/ppo_{tag}_seed{seed}", minutes=minutes, sku=sku)


def sku_stages(sku: str) -> dict[str, list[Job]]:
    """The per-product stages (2 to 7). Output paths are written as results/..., figures/...
    and placed under the product's own folders."""
    cfg = load_config(sku=sku)
    oul = ["--action-mode", "order_up_to"]

    def sweep_backlog(r):
        b = list(cfg["costs"]["backlog"])
        b[0] = float(r) * cfg["costs"]["holding"][0]
        return f"costs.backlog={b}"

    def J(name, cmd, outputs, minutes):
        outs = [re.sub(r"^(results|figures)/", rf"\1/{sku}/", o) for o in outputs]
        return Job(name, cmd, outs, minutes=minutes, sku=sku)

    def T(*a):
        return train(sku, *a)

    st = {}
    st["baselines"] = [
        J("tune_default", ["-m", "src.baselines.tune_baselines", "--tag", "default"],
          ["results/baseline_params_default.json"], 20),
        J("tune_robust", ["-m", "src.baselines.tune_baselines", "--tag", "robust", "--set", RAND],
          ["results/baseline_params_robust.json"], 20),
        *[J(f"tune_b{r}", ["-m", "src.baselines.tune_baselines", "--tag", f"b{r}", "--trials", "200",
                           "--set", sweep_backlog(r)], [f"results/baseline_params_b{r}.json"], 15) for r in SWEEP_RATIOS],
        J("lars_tune", ["-m", "src.teammates.lars_train", "--tune"], ["results/lars_anchor_params.json"], 2),
        J("rule_based_tune", ["-m", "src.teammates.rule_based"], ["results/rule_based_params.json"], 3),
    ]
    st["train"] = [
        *[T("abl_oul", s, 2_000_000, 36, *oul) for s in range(3)],
        *[T("main", s, 3_000_000, 39, "--action-mode", "s_S") for s in range(3)],
        T("abl_qty", 0, 2_000_000, 35, "--action-mode", "quantity"),
        T("abl_bw", 0, 2_000_000, 37, "--action-mode", "s_S", "--bullwhip-penalty", "0.01"),
    ]
    st["select"] = [
        J("select_model", ["-m", "src.eval.select_model", "--candidates", "main", "abl_oul"],
          ["results/selected_model.json", "results/model_selection_val.csv"], 2),
    ]
    st["variants"] = [
        *[T("robust", s, 3_000_000, 20, *oul, "--obs-lead-time", "--set", RAND) for s in range(3)],
        *[T(f"b{r}", 0, 2_000_000, 12, *oul, "--set", sweep_backlog(r)) for r in SWEEP_RATIOS],
        *[T("marl", s, 2_000_000, 18, "--marl", *oul) for s in range(3)],
        *[T("marl_lr", s, 2_000_000, 14, "--marl", "--lr", "1e-4", "--lr-decay", *oul) for s in range(3)],
        *[T("marl_comm", s, 2_000_000, 32, "--marl", "--comm", *oul) for s in range(3)],
        *[T(tag, s, 2_000_000, 38, "--marl", "--comm", "--msg-dim", msg, "--lr", "1e-4", "--lr-decay", *oul)
          for tag, msg in (("marl_comm_lr", "64"), ("marl_comm_s16", "16")) for s in range(3)],
    ]
    # the teammates' methods, retrained on our simulator (src/teammates/)
    anh = ["--action-mode", "quantity", "--n-envs", "1", "--n-steps", "256", "--batch-size", "64", "--lr", "1e-4",
           "--net", "64", "64", "--log-std-init", "0", "--max-grad-norm", "1e9", "--init", "xavier",
           "--eval-every", "25600", "--set", "env.horizon=128"]
    st["team"] = [
        *[T("team_anh", s, 384_000, 20, *anh) for s in range(3)],
        *[Job(f"team_lars_seed{s}", ["-m", "src.teammates.lars_train", "--seed", str(s)],
              [f"models/{sku}/team_lars_seed{s}/model.pt"], minutes=12, sku=sku) for s in range(3)],
    ]
    st["validation"] = [
        J("comm_val_all", ["-m", "src.eval.evaluate", "--split", "val", "--out-prefix", "val_comm_all",
                           "--tags", "@main", "marl", *COMM_VARIANTS], ["results/val_comm_all_summary.csv"], 3),
        J("comm_val_select", ["-m", "src.eval.select_comm", "--prefix", "val_comm_all"],
          ["results/selected_comm.json", "results/comm_selection_val.csv"], 1),
        J("comm_val_eval", ["-m", "src.eval.evaluate", "--split", "val", "--out-prefix", "val_comm",
                            "--tags", *COMM_TAGS], ["results/val_comm_summary.csv"], 2),
        J("comm_val_compare", ["-m", "src.eval.marl_compare", "--prefix", "val_comm"],
          ["results/val_comm_marl_compare.csv"], 1),
        J("comm_val_attention", ["-m", "src.eval.attention_map", "--split", "val"], ["results/val_attention.csv"], 2),
        J("control_val", ["-m", "src.eval.evaluate", "--split", "val", "--out-prefix", "val_control",
                          "--tags", "@main", "marl", "marl_lr", "@comm"], ["results/val_control_summary.csv"], 3),
        J("comm_2x2", ["-m", "src.eval.comm_2x2"], ["results/val_comm_2x2.csv"], 1),
    ]
    st["test"] = [
        J("final_headline", ["-m", "src.eval.evaluate", "--split", "test", "--extra-baseline-tags", "robust"],
          ["results/test_summary.csv"], 3),
        J("final_sensitivity", ["-m", "src.eval.sensitivity", "--split", "test", "--extra-baseline-tags", "robust"],
          ["results/sensitivity_test.csv"], 7),
        J("final_cost_sweep", ["-m", "src.eval.cost_sweep", "--stage", "eval", "--split", "test"],
          ["results/cost_sweep_test.csv"], 5),
        J("final_ablation", ["-m", "src.eval.evaluate", "--split", "test", "--out-prefix", "ablation_test",
                             "--tags", "abl_oul", "main", "abl_qty", "abl_bw"], ["results/ablation_test_summary.csv"], 3),
        # these two rewrite the files above with the multi-agent rows added
        J("marl_headline", ["-m", "src.eval.evaluate", "--split", "test", "--extra-baseline-tags", "robust",
                            "--tags", "@main", "robust", "marl"], ["results/test_summary.csv::MARL (decentralized)"], 3),
        J("marl_sensitivity", ["-m", "src.eval.sensitivity", "--split", "test", "--extra-baseline-tags", "robust",
                               "--tags", "@main", "robust", "marl"], ["results/sensitivity_test.csv::MARL (decentralized)"], 8),
        J("marl_compare", ["-m", "src.eval.marl_compare"], ["results/test_marl_compare.csv"], 1),
        J("comm_test_eval", ["-m", "src.eval.evaluate", "--split", "test", "--out-prefix", "test_comm",
                             "--tags", *COMM_TAGS], ["results/test_comm_summary.csv"], 3),
        J("comm_test_compare", ["-m", "src.eval.marl_compare", "--prefix", "test_comm"],
          ["results/test_comm_marl_compare.csv"], 1),
        J("comm_test_attention", ["-m", "src.eval.attention_map", "--split", "test"], ["results/test_attention.csv"], 2),
        J("comm_test_sensitivity", ["-m", "src.eval.sensitivity", "--split", "test", "--out-prefix",
                                    "sensitivity_comm", "--tags", *COMM_TAGS], ["results/sensitivity_comm_test.csv"], 8),
        J("team_val", ["-m", "src.teammates.evaluate_team", "--split", "val"], ["results/team_val_summary.csv"], 3),
        J("team_test", ["-m", "src.teammates.evaluate_team", "--split", "test"], ["results/team_test_summary.csv"], 3),
        J("team_stress", ["-m", "src.teammates.stress_team"], ["results/team_stress_test.csv"], 15),
    ]
    return st


STAGES = [  # name, description, training stage (all jobs in parallel)?, shared (not per product)?
    ("data", "Download M5 calendar (automatic) and exploratory data analysis of the products", False, True),
    ("baselines", "Tune the classical baselines with Optuna (training period only)", True, False),
    ("train", "Train the single-agent PPO designs (main design candidates + ablations)", True, False),
    ("select", "Pick the main action design on VALIDATION cost", False, False),
    ("variants", "Train robust PPO, cost-sweep PPO and the multi-agent variants", True, False),
    ("validation", "Validation-only analysis: pick the communication variant, matched control", False, False),
    ("team", "Retrain the teammates' methods (Anh: PPO, Lars: Echelon-HAPPO) on our simulator", True, False),
    ("test", "ONE-TIME evaluation on the held-out TEST period", False, False),
    ("report", "Cross-product report figures, PDF (needs tectonic) and Word file (needs pandoc)", False, True),
]


def build_stages(skus: list[str]) -> dict[str, tuple[str, bool, list[Job]]]:
    """stage name -> (description, training stage?, jobs). Per-product stages hold the jobs of
    every chosen product, product by product."""
    shared = {
        "data": [
            Job("download_m5", ["-m", "src.data.download"],
                ["data/raw/m5/calendar.csv", "data/raw/m5/sales_train_evaluation.csv"], minutes=3),
            Job("eda", ["-m", "src.data.eda"],
                ["figures/eda_timeseries.png", "figures/eda_adi_cv2.png", "figures/eda_panel.png",
                 "results/eda_split_stats.csv"], minutes=2),
        ],
        "report": [Job("report_figure", ["-m", "src.eval.report_figure"],
                       ["figures/report_cost_index.png", "figures/report_training_curves.png"], minutes=1),
                   Job("team_table", ["-m", "src.teammates.evaluate_team", "--combine"],
                       ["results/report_team_comparison.csv"], minutes=1),
                   Job("team_stress_table", ["-m", "src.teammates.stress_team", "--combine"],
                       ["results/report_team_stress.csv"], minutes=1)],
    }
    if shutil.which("tectonic"):
        shared["report"].append(Job("report_pdf", ["@tectonic", "-X", "compile", "group5_report.tex"],
                                    ["report/group5_report.pdf"], minutes=1, cwd="report"))
    if shutil.which("pandoc"):
        shared["report"].append(Job("report_docx", ["report/build_docx.py"], ["report/group5_report.docx"], minutes=1))
    per_sku = {s: sku_stages(s) for s in skus}
    return {name: (desc, par, shared[name] if is_shared else [j for s in skus for j in per_sku[s][name]])
            for name, desc, par, is_shared in STAGES}


def launch(job: Job) -> subprocess.Popen:
    if job.cmd[0].startswith("@"):        # an external program instead of a python module
        cmd = [shutil.which(job.cmd[0][1:]) or job.cmd[0][1:], *job.cmd[1:]]
    else:
        cmd = [sys.executable, "-W", "ignore", *job.cmd]
    env = dict(os.environ)
    if job.sku:
        env["INV_SKU"] = job.sku           # the child reads and writes this product's folders
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    else:
        kw["preexec_fn"] = lambda: os.nice(10)
    log_dir = log_dir_of(job)
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / f"{job.name}.log", "w") as log:   # the child keeps its own handle
        return subprocess.Popen(cmd, cwd=ROOT / job.cwd, stdout=log, stderr=subprocess.STDOUT, env=env, **kw)


def log_dir_of(job: Job):
    return ROOT / "results" / job.sku / "logs" if job.sku else ROOT / "results" / "logs"


def run_stage(jobs: list[Job], parallel: int, training: bool) -> list[str]:
    """Run jobs, at most `parallel` at a time. In a training stage every job is independent.
    Otherwise the jobs of one product form a chain that runs in order (later jobs read earlier
    outputs), while chains of different products run side by side. Returns failed job labels."""
    chains: dict[str, list[Job]] = {}
    for i, j in enumerate(jobs):
        chains.setdefault(str(i) if training else j.sku, []).append(j)
    running, failed, busy = [], [], set()
    while any(chains.values()) or running:
        for key, chain in chains.items():
            if chain and key not in busy and len(running) < parallel:
                job = chain.pop(0)
                running.append((key, job, launch(job), time.time()))
                busy.add(key)
                print(f"  [{time.strftime('%H:%M')}] start  {job.label}", flush=True)
        time.sleep(2)
        for item in list(running):
            key, job, p, t0 = item
            if p.poll() is None:
                continue
            running.remove(item)
            busy.discard(key)
            mins = (time.time() - t0) / 60
            if p.returncode == 0:
                print(f"  [{time.strftime('%H:%M')}] done   {job.label} ({mins:.1f} min)", flush=True)
            else:
                failed.append(job.label)
                chains[key] = []           # later jobs of this chain need this one's output
                print(f"  [{time.strftime('%H:%M')}] FAILED {job.label} (exit {p.returncode}); "
                      f"see {log_dir_of(job).relative_to(ROOT).as_posix()}/{job.name}.log", flush=True)
    return failed


def main() -> int:
    names = [n for n, *_ in STAGES]
    all_skus = sku_list()
    ap = argparse.ArgumentParser(description="Run the project end to end.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="stages, in order: " + ", ".join(names))
    ap.add_argument("--list", action="store_true", help="show stages and jobs (done / pending) and exit")
    ap.add_argument("--sku", nargs="+", default=["all"], choices=["all", *all_skus],
                    help="products to run (default: all). Shared stages (data, report) always run.")
    ap.add_argument("--stages", nargs="+", choices=names, help="run only these stages (kept in pipeline order)")
    ap.add_argument("--from", dest="start", choices=names, help="run this stage and every later one")
    ap.add_argument("--overwrite", action="store_true",
                    help="rerun jobs even if their outputs exist (overwrites shipped models/results)")
    ap.add_argument("--parallel", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)),
                    help="jobs at a time (default: half the CPU cores, at most 4)")
    args = ap.parse_args()
    skus = all_skus if "all" in args.sku else [s for s in all_skus if s in args.sku]
    stages = build_stages(skus)

    chosen = names
    if args.start:
        chosen = names[names.index(args.start):]
    if args.stages:
        chosen = [n for n in chosen if n in args.stages]

    total_left, total_all = 0.0, 0.0
    plan = []
    for n in chosen:
        desc, par, jobs = stages[n]
        todo = [j for j in jobs if args.overwrite or not j.done()]
        plan.append((n, desc, par, jobs, todo))
        total_all += sum(j.minutes for j in jobs)
        total_left += sum(j.minutes for j in todo)

    if args.list:
        # step numbers follow the step-by-step list in the README: shared jobs, then the
        # per-product pipeline (the same numbers for every product)
        order, seen = {}, set()
        for _, _, js in stages.values():
            for j in js:
                if j.name not in seen:
                    seen.add(j.name)
                    order[j.name] = len(order) + 1
        for n, desc, par, jobs, todo in plan:
            print(f"\n[{n}] {desc}" + ("  (parallel)" if par else ""))
            for j in jobs:
                state = "pending" if j in todo else "done"
                cmd = " ".join(j.cmd)[1:] if j.cmd[0].startswith("@") else "python " + " ".join(j.cmd)
                where = f"(in {j.cwd}/) " if j.cwd else ""
                who = f"[{j.sku}] " if j.sku else ""
                print(f"  {order[j.name]:>2}. {state:8s} {who}{j.name:24s} ~{j.minutes:>3.0f} min   {where}{cmd}")
        print(f"\nProducts: {', '.join(skus)}. Rough single-core time: {total_left / 60:.1f} h pending of "
              f"{total_all / 60:.1f} h in total. Jobs run {args.parallel} at a time.")
        return 0

    if total_left == 0:
        print("Nothing to do: every output already exists. Use --list to see the jobs, or --overwrite to "
              "reproduce them from scratch (this replaces the shipped models and results).")
        return 0

    print(f"Running {len(chosen)} stage(s) for {', '.join(skus)}; about {total_left / 60:.1f} single-core hours "
          f"of work, {args.parallel} job(s) at a time at below-normal priority.")
    t0 = time.time()
    for n, desc, par, jobs, todo in plan:
        skipped = len(jobs) - len(todo)
        print(f"\n[{n}] {desc}: {len(todo)} to run" + (f", {skipped} already done (skipped)" if skipped else ""),
              flush=True)
        if not todo:
            continue
        failed = run_stage(todo, args.parallel, par)
        if failed:
            print(f"\nStopped: {len(failed)} job(s) failed in stage '{n}': {', '.join(failed)}. "
                  f"Later stages depend on them. Fix the cause, then rerun the same command to resume.")
            return 1
    print(f"\nAll stages finished in {(time.time() - t0) / 3600:.1f} h. "
          f"Results: results/<SKU>/, figures/<SKU>/, report/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

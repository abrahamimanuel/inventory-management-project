"""Low-impact job queue: runs training jobs at BELOW-NORMAL priority, a few at a time.

Lets the project train on a shared machine without disrupting other work. Windows
always schedules normal-priority programs first. Everything is CPU-only.

Usage:
  python -m src.run_queue --preset retrain_oul --parallel 3
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from src.utils import RESULTS, ROOT, load_config

RAND = "env.randomize={lt_spread: [0.5, 2.5], disruption_prob: [0.0, 0.2]}"
SWEEP_RATIOS = [2, 5, 20, 50]


def preset_retrain_oul() -> list[tuple[str, list[str]]]:
    """Robust PPO and cost-sweep PPO, retrained with the validation-selected order-up-to action."""
    cfg = load_config()
    jobs = []
    for s in range(3):
        jobs.append((f"ppo_robust_seed{s}", ["-m", "src.rl.train_ppo", "--timesteps", "3000000", "--tag", "robust",
                                             "--seed", str(s), "--action-mode", "order_up_to", "--obs-lead-time",
                                             "--set", RAND]))
    for r in SWEEP_RATIOS:
        b = list(cfg["costs"]["backlog"])
        b[0] = float(r) * cfg["costs"]["holding"][0]
        jobs.append((f"ppo_b{r}_seed0", ["-m", "src.rl.train_ppo", "--timesteps", "2000000", "--tag", f"b{r}",
                                         "--seed", "0", "--action-mode", "order_up_to",
                                         "--set", f"costs.backlog={b}"]))
    return jobs


def preset_final_test() -> list[tuple[str, list[str]]]:
    """The one-time final evaluation on the held-out TEST period (writes results/ and figures/)."""
    return [
        ("final_headline", ["-m", "src.eval.evaluate", "--split", "test", "--extra-baseline-tags", "robust"]),
        ("final_sensitivity", ["-m", "src.eval.sensitivity", "--split", "test", "--extra-baseline-tags", "robust"]),
        ("final_cost_sweep", ["-m", "src.eval.cost_sweep", "--stage", "eval", "--split", "test"]),
        ("final_ablation", ["-m", "src.eval.evaluate", "--split", "test", "--out-prefix", "ablation_test",
                            "--tags", "abl_oul", "main", "abl_qty", "abl_bw"]),
    ]


def preset_marl() -> list[tuple[str, list[str]]]:
    """Decentralised multi-agent PPO (one actor per tier, local info), same budget as the main PPO."""
    return [(f"ppo_marl_seed{s}", ["-m", "src.rl.train_ppo", "--marl", "--action-mode", "order_up_to",
                                   "--timesteps", "2000000", "--tag", "marl", "--seed", str(s)]) for s in range(3)]


def preset_marl_test() -> list[tuple[str, list[str]]]:
    """Single-agent vs multi-agent on the TEST period (headline table, figures, stress tests)."""
    return [
        ("marl_headline", ["-m", "src.eval.evaluate", "--split", "test", "--extra-baseline-tags", "robust",
                           "--tags", "abl_oul", "robust", "marl"]),
        ("marl_sensitivity", ["-m", "src.eval.sensitivity", "--split", "test", "--extra-baseline-tags", "robust",
                              "--tags", "abl_oul", "robust", "marl"]),
    ]


def preset_marl_comm() -> list[tuple[str, list[str]]]:
    """Variant A: decentralised agents with full (64-dim) attention communication, same budget."""
    return [(f"ppo_marl_comm_seed{s}", ["-m", "src.rl.train_ppo", "--marl", "--comm", "--action-mode",
                                        "order_up_to", "--timesteps", "2000000", "--tag", "marl_comm",
                                        "--seed", str(s)]) for s in range(3)]


def preset_marl_comm_stable() -> list[tuple[str, list[str]]]:
    """Variant A, stabilised: lower, linearly decaying learning rate; 64- and 16-number messages."""
    jobs = []
    for tag, msg in (("marl_comm_lr", "64"), ("marl_comm_s16", "16")):
        for s in range(3):
            jobs.append((f"ppo_{tag}_seed{s}", ["-m", "src.rl.train_ppo", "--marl", "--comm", "--msg-dim", msg,
                                                "--lr", "1e-4", "--lr-decay", "--action-mode", "order_up_to",
                                                "--timesteps", "2000000", "--tag", tag, "--seed", str(s)]))
    return jobs


def preset_marl_lr() -> list[tuple[str, list[str]]]:
    """Control for the communication result: plain MARL (no messages) with the SAME decaying lr."""
    return [(f"ppo_marl_lr_seed{s}", ["-m", "src.rl.train_ppo", "--marl", "--lr", "1e-4", "--lr-decay",
                                      "--action-mode", "order_up_to", "--timesteps", "2000000",
                                      "--tag", "marl_lr", "--seed", str(s)]) for s in range(3)]


def preset_marl_lr_val() -> list[tuple[str, list[str]]]:
    """VALIDATION: matched comparison, both multi-agent versions trained with the decaying lr."""
    return [("control_val", ["-m", "src.eval.evaluate", "--split", "val", "--out-prefix", "val_control",
                             "--tags", "abl_oul", "marl", "marl_lr", "@comm"])]


COMM_TAGS = ["abl_oul", "marl", "@comm"]   # @comm = communication variant picked on validation
COMM_VARIANTS = ["marl_comm", "marl_comm_lr", "marl_comm_s16"]


def preset_marl_comm_val() -> list[tuple[str, list[str]]]:
    """VALIDATION only: compare the communication variants, pick one, then build the comparison
    (run with --parallel 1: later steps read earlier outputs)."""
    return [
        ("comm_val_all", ["-m", "src.eval.evaluate", "--split", "val", "--out-prefix", "val_comm_all",
                          "--tags", "abl_oul", "marl", *COMM_VARIANTS]),
        ("comm_val_select", ["-m", "src.eval.select_comm", "--prefix", "val_comm_all"]),
        ("comm_val_eval", ["-m", "src.eval.evaluate", "--split", "val", "--out-prefix", "val_comm",
                           "--tags", *COMM_TAGS]),
        ("comm_val_compare", ["-m", "src.eval.marl_compare", "--prefix", "val_comm"]),
        ("comm_val_attention", ["-m", "src.eval.attention_map", "--split", "val"]),
    ]


def preset_marl_comm_test() -> list[tuple[str, list[str]]]:
    """One-time TEST evaluation of variant A, with its own file names so earlier results stay intact."""
    return [
        ("comm_test_eval", ["-m", "src.eval.evaluate", "--split", "test", "--out-prefix", "test_comm",
                            "--tags", *COMM_TAGS]),
        ("comm_test_compare", ["-m", "src.eval.marl_compare", "--prefix", "test_comm"]),
        ("comm_test_attention", ["-m", "src.eval.attention_map", "--split", "test"]),
        ("comm_test_sensitivity", ["-m", "src.eval.sensitivity", "--split", "test", "--out-prefix",
                                   "sensitivity_comm", "--tags", *COMM_TAGS]),
    ]


PRESETS = {"retrain_oul": preset_retrain_oul, "final_test": preset_final_test,
           "marl": preset_marl, "marl_test": preset_marl_test, "marl_comm": preset_marl_comm,
           "marl_comm_stable": preset_marl_comm_stable, "marl_lr": preset_marl_lr,
           "marl_lr_val": preset_marl_lr_val, "marl_comm_val": preset_marl_comm_val, "marl_comm_test": preset_marl_comm_test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), required=True)
    ap.add_argument("--parallel", type=int, default=3)
    args = ap.parse_args()

    below_normal = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    queue = PRESETS[args.preset]()
    running: list[tuple[str, subprocess.Popen]] = []
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    print(f"{len(queue)} jobs, {args.parallel} at a time, below-normal priority", flush=True)

    while queue or running:
        while queue and len(running) < args.parallel:
            name, cmd = queue.pop(0)
            log = open(RESULTS / "logs" / f"{name}.log", "w")
            p = subprocess.Popen([sys.executable, "-W", "ignore", *cmd], cwd=ROOT, stdout=log,
                                 stderr=subprocess.STDOUT, creationflags=below_normal)
            running.append((name, p))
            print(f"[{time.strftime('%H:%M')}] started  {name}", flush=True)
        time.sleep(10)
        for name, p in list(running):
            if p.poll() is not None:
                running.remove((name, p))
                status = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode})"
                print(f"[{time.strftime('%H:%M')}] finished {name}: {status}", flush=True)
    print("all jobs finished", flush=True)


if __name__ == "__main__":
    main()

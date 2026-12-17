"""Train a PPO replenishment agent on the multi-echelon environment.

Episodes are random 365-day windows from the training split. Every ``--eval-every``
steps, the deterministic policy is scored on the full validation period by total cost
(what the supply chain actually pays, not the scaled reward), and the best checkpoint
is saved. This script never reads the test split.

Usage:
  python -m src.rl.train_ppo --action-mode order_up_to --tag abl_oul --seed 0   # the selected main design
  python -m src.rl.train_ppo --action-mode s_S --timesteps 3000000 --tag main     # (s, S) action, the alternative
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.eval.metrics import evaluate
from src.rl.marl import CommPolicy, DecentralizedPolicy
from src.rl.policies import RLPolicy
from src.utils import MODELS, apply_sets, get_splits, load_config, make_env


class ValCostCallback(BaseCallback):
    def __init__(self, env_fn, out_dir, eval_every, seeds):
        super().__init__()
        self.env_fn, self.out_dir, self.eval_every, self.seeds = env_fn, out_dir, eval_every, seeds
        self.best = np.inf
        self.log = []
        self.last = 0
        self.t0 = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last < self.eval_every:
            return True
        self.last = self.num_timesteps
        df = evaluate(self.env_fn, RLPolicy(self.model), self.seeds)
        cost = df["total_cost"].mean()
        row = {"timesteps": self.num_timesteps, "val_cost": cost, "fill_rate": df["fill_rate"].mean(),
               "bullwhip_Factory": df["bullwhip_Factory"].mean(), "minutes": (time.time() - self.t0) / 60}
        self.log.append(row)
        pd.DataFrame(self.log).to_csv(self.out_dir / "val_curve.csv", index=False)
        if cost < self.best:
            self.best = cost
            self.model.save(self.out_dir / "best_model")
        print(f"[{row['minutes']:5.1f} min] step {self.num_timesteps:>9,}  val cost {cost:>10,.0f}  "
              f"fill {row['fill_rate']:.3f}  best {self.best:,.0f}", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--action-mode", default="s_S", choices=["s_S", "order_up_to", "quantity"])
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--bullwhip-penalty", type=float, default=0.0)
    ap.add_argument("--obs-lead-time", action="store_true", help="observe recent realised lead times")
    ap.add_argument("--marl", action="store_true",
                    help="decentralised multi-agent: one actor per tier on LOCAL observations (CTDE)")
    ap.add_argument("--actor-net", type=int, nargs="+", default=[64, 64], help="MARL per-tier actor layers")
    ap.add_argument("--comm", action="store_true",
                    help="with --marl: agents exchange learned messages via multi-head attention")
    ap.add_argument("--msg-dim", type=int, default=64, help="message size per agent (with --comm)")
    ap.add_argument("--n-heads", type=int, default=4, help="attention heads (with --comm)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-decay", action="store_true",
                    help="decay the learning rate linearly from --lr to 10%% of it over training")
    ap.add_argument("--n-steps", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--net", type=int, nargs="+", default=[128, 128])
    ap.add_argument("--log-std-init", type=float, default=-0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--init", default="ortho", choices=["ortho", "xavier"],
                    help="weight init: SB3 orthogonal, or Glorot/Xavier with zero bias (Geevers et al. 2024)")
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--vec", default="dummy", choices=["dummy", "subproc"],
                    help="dummy = all envs in one process (robust on Windows, enough for this fast env)")
    ap.add_argument("--set", nargs="*", default=[], help='config overrides, e.g. "costs.backlog=[20,3,2]"')
    args = ap.parse_args()

    torch.set_num_threads(1)
    cfg = apply_sets(load_config(args.config), args.set)
    splits = get_splits(cfg)
    env_kwargs = dict(action_mode=args.action_mode, bullwhip_penalty=args.bullwhip_penalty,
                      obs_lead_time=args.obs_lead_time, obs_mode="local" if args.marl else "global")

    def train_env_fn(rank):
        def _f():
            env = Monitor(make_env(cfg, "train", splits, **env_kwargs))
            env.reset(seed=args.seed * 1000 + rank)
            return env
        return _f

    Vec = SubprocVecEnv if args.vec == "subproc" else DummyVecEnv
    vec = Vec([train_env_fn(r) for r in range(args.n_envs)])
    out_dir = MODELS / f"ppo_{args.tag}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    if args.marl:
        if args.action_mode == "s_S":
            raise SystemExit("--marl supports one action per tier: use --action-mode order_up_to or quantity")
        probe = make_env(cfg, "train", splits, **env_kwargs)
        policy = CommPolicy if args.comm else DecentralizedPolicy
        policy_kwargs = dict(n_tiers=probe.n, local_dim=probe.local_dim, actor_hidden=args.actor_net,
                             critic_hidden=args.net, log_std_init=args.log_std_init)
        if args.comm:
            policy_kwargs.update(msg_dim=args.msg_dim, n_heads=args.n_heads)
    else:
        policy = "MlpPolicy"
        policy_kwargs = dict(net_arch=dict(pi=args.net, vf=args.net), log_std_init=args.log_std_init)
        if args.init == "xavier":
            policy_kwargs["ortho_init"] = False
    lr = args.lr
    if args.lr_decay:
        lr = lambda progress_remaining: args.lr * (0.1 + 0.9 * progress_remaining)  # noqa: E731
    model = PPO(policy, vec, learning_rate=lr, n_steps=args.n_steps,
                batch_size=args.batch_size, gamma=args.gamma, gae_lambda=0.95, ent_coef=args.ent_coef,
                max_grad_norm=args.max_grad_norm, policy_kwargs=policy_kwargs,
                seed=args.seed, device="cpu", verbose=0,
                tensorboard_log=str(MODELS / "tb"))
    if args.init == "xavier":
        for layer in model.policy.modules():
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
    cb = ValCostCallback(lambda: make_env(cfg, "val", splits, **env_kwargs), out_dir,
                         args.eval_every, seeds=list(range(5)))
    model.learn(total_timesteps=args.timesteps, callback=cb, tb_log_name=f"{args.tag}_seed{args.seed}")
    model.save(out_dir / "last_model")
    vec.close()
    print(f"done. best val cost {cb.best:,.0f}  -> {out_dir}")


if __name__ == "__main__":
    main()

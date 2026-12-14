"""Wrap a trained Stable-Baselines3 model so it plugs into the same evaluation harness as the baselines."""
from __future__ import annotations

import numpy as np


class RLPolicy:
    uses_obs = True

    def __init__(self, model, name: str = "PPO (RL)"):
        self.model = model
        self.name = name

    def act(self, env, obs) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=True)
        return env.action_to_orders(action)

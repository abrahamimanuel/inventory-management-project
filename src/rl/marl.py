"""Decentralised multi-agent policy: one actor per tier, trained jointly (CTDE).

Centralised Training, Decentralised Execution:
  * EXECUTION: each tier's actor reads ONLY its own local observation block (see the env's
    ``obs_mode="local"``) and outputs only its own order-up-to target. The Warehouse never
    sees customer demand, only the Retailer's orders. The Factory only sees Warehouse orders.
  * TRAINING: a critic that sees all blocks estimates the value of the shared objective
    (total supply-chain cost). The critic is used only for learning, never for decisions.

All agents share one reward (cooperative team), so this measures what learning can do when
information is NOT shared across tiers, compared with the centralised single-agent PPO.
"""
from __future__ import annotations

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn


def _mlp(in_dim: int, hidden: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.Tanh()]
        in_dim = h
    return nn.Sequential(*layers)


class DecentralizedExtractor(nn.Module):
    """Separate actor torsos per tier (local input only) and one centralised critic torso."""

    def __init__(self, n_tiers: int, local_dim: int, actor_hidden: list[int], critic_hidden: list[int]):
        super().__init__()
        self.n, self.d = n_tiers, local_dim
        self.actors = nn.ModuleList([_mlp(local_dim, actor_hidden) for _ in range(n_tiers)])
        self.critic = _mlp(n_tiers * local_dim, critic_hidden)
        self.latent_dim_pi = n_tiers * actor_hidden[-1]
        self.latent_dim_vf = critic_hidden[-1]

    def forward_actor(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([a(x[:, i * self.d:(i + 1) * self.d]) for i, a in enumerate(self.actors)], dim=1)

    def forward_critic(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def forward(self, x: torch.Tensor):
        return self.forward_actor(x), self.forward_critic(x)


class BlockLinear(nn.Module):
    """Action head per tier: tier i's action depends only on tier i's actor latent."""

    def __init__(self, n_blocks: int, in_per_block: int, out_per_block: int):
        super().__init__()
        self.k = in_per_block
        self.heads = nn.ModuleList([nn.Linear(in_per_block, out_per_block) for _ in range(n_blocks)])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([h(z[:, i * self.k:(i + 1) * self.k]) for i, h in enumerate(self.heads)], dim=1)


class DecentralizedPolicy(ActorCriticPolicy):
    def __init__(self, *args, n_tiers: int = 3, local_dim: int = 17,
                 actor_hidden=(64, 64), critic_hidden=(128, 128), **kwargs):
        self.n_tiers, self.local_dim = n_tiers, local_dim
        self.actor_hidden, self.critic_hidden = list(actor_hidden), list(critic_hidden)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = DecentralizedExtractor(self.n_tiers, self.local_dim,
                                                    self.actor_hidden, self.critic_hidden)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        # replace SB3's dense action head (which would mix tiers) with a block-diagonal one
        out_per = self.action_space.shape[0] // self.n_tiers
        self.action_net = BlockLinear(self.n_tiers, self.actor_hidden[-1], out_per)
        for m in self.action_net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


# --------------------------------------------------------------------------------------------
# Variant A: decentralised agents that COMMUNICATE through multi-head attention
# --------------------------------------------------------------------------------------------
class CommExtractor(nn.Module):
    """Per-tier encoder -> message -> attention over OTHER tiers' messages -> per-tier head.

    Agent i never reads another tier's raw observation, only the learned message that tier
    chooses to send. A 64-number message (the default) is as wide as the tier's own encoding,
    so it can pass on everything the tier knows: this is the "full communication" setting. Attention weights (who listens
    to whom) are kept in ``last_attn`` for interpretation.
    """

    def __init__(self, n_tiers: int, local_dim: int, enc_dim: int, msg_dim: int, n_heads: int,
                 actor_hidden: list[int], critic_hidden: list[int]):
        super().__init__()
        self.n, self.d = n_tiers, local_dim
        self.encoders = nn.ModuleList([nn.Sequential(nn.Linear(local_dim, enc_dim), nn.Tanh())
                                       for _ in range(n_tiers)])
        self.msg = nn.ModuleList([nn.Linear(enc_dim, msg_dim) for _ in range(n_tiers)])
        self.query = nn.ModuleList([nn.Linear(enc_dim, msg_dim) for _ in range(n_tiers)])
        self.attn = nn.MultiheadAttention(msg_dim, n_heads, batch_first=True)
        self.heads = nn.ModuleList([_mlp(enc_dim + msg_dim, actor_hidden) for _ in range(n_tiers)])
        self.critic = _mlp(n_tiers * local_dim, critic_hidden)
        # an agent attends only to the OTHER agents (True = blocked)
        self.register_buffer("self_mask", torch.eye(n_tiers, dtype=torch.bool))
        self.latent_dim_pi = n_tiers * actor_hidden[-1]
        self.latent_dim_vf = critic_hidden[-1]
        self.last_attn = None

    def forward_actor(self, x: torch.Tensor) -> torch.Tensor:
        enc = [e(x[:, i * self.d:(i + 1) * self.d]) for i, e in enumerate(self.encoders)]
        msgs = torch.stack([m(enc[i]) for i, m in enumerate(self.msg)], dim=1)     # (B, n, msg)
        qs = torch.stack([q(enc[i]) for i, q in enumerate(self.query)], dim=1)     # (B, n, msg)
        ctx, w = self.attn(qs, msgs, msgs, attn_mask=self.self_mask, need_weights=True)
        self.last_attn = w.detach()                                              # (B, n, n), head-averaged
        return torch.cat([h(torch.cat([enc[i], ctx[:, i]], dim=1)) for i, h in enumerate(self.heads)], dim=1)

    def forward_critic(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def forward(self, x: torch.Tensor):
        return self.forward_actor(x), self.forward_critic(x)


class CommPolicy(DecentralizedPolicy):
    def __init__(self, *args, enc_dim: int = 64, msg_dim: int = 64, n_heads: int = 4, **kwargs):
        self.enc_dim, self.msg_dim, self.n_heads = enc_dim, msg_dim, n_heads
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = CommExtractor(self.n_tiers, self.local_dim, self.enc_dim, self.msg_dim,
                                           self.n_heads, self.actor_hidden, self.critic_hidden)

"""Step 2: our multi-agent algorithm, Echelon-HAPPO.

HOW IT WORKS (overview)
-----------------------
The supply chain has three agents: store, warehouse and factory. Each agent has its
own small neural network, its "actor". The actor looks at the state of the whole
chain and outputs 3 numbers: corrections to the reorder point s, the order size Q
and the smoothing gain alpha of the tuned echelon (s,S) rule. If all numbers are 0,
the agent follows the tuned rule exactly, so learning starts from the best
classical policy. An echelon only places an order on its decision days, i.e. when
its echelon stock has fallen to its reorder point (event-driven).

Training repeats the same loop ("iteration") 200 times:
  1. Play       16 copies of the chain each play 180 days of calibration data. They
                form groups of 4 copies that see the same demand and lead times.
  2. Judge      A second network, the "critic" (only used in training), estimates
                how good each situation is. From it we compute for every decision
                how much better or worse than expected it was (the "advantage"),
                compared with the other copies in its group.
  3. Critic     The critic is trained to predict future costs more accurately.
  4. Actors     The three actors are improved one after another (HAPPO). Each makes
                good decisions more likely and bad ones less likely, but only in
                small steps (PPO clipping), so learning stays stable.
  5. Check      Every 20 iterations the policy is tested on the whole calibration
                period. The best version is kept at the end.

USAGE (same interface as Stable-Baselines3, like the library baseline)
-----
    model = EchelonHAPPO(seed=0).learn(total_timesteps=576_000)
    action, _ = model.predict(observation, deterministic=True)
    orders = model.predict_orders(env)        # action -> today's order quantities
    model.save(path);  model = EchelonHAPPO.load(path)

THE SIX PARTS (each can be switched off for the ablation study)
---------------
1. sequential=True    HAPPO (Kuba et al. 2022; for inventory: Liu et al. 2025):
                      agents are updated one after another in a random order. The
                      next agent's advantage is multiplied by M = how much the
                      already-updated agents changed, so it adapts to their new
                      behaviour.
2. beta=0.25          Mixed reward (Liu et al. 2025): agent i gets
                      (1 - beta) * chain cost + beta * its own echelon cost.
3. group=4            Common random numbers: copies in a group share demand and
                      lead times. Comparing each advantage with its group's mean
                      removes the luck of the draw.
4. anchor_coef=0.5    Penalty on the distance from the tuned rule, fading to 0.
                      Stops early, noisy updates from drifting away.
5. event_driven=True  Agents decide only on decision days and are trained only on
                      those days. With daily decisions, exploration noise on s fires
                      orders at random (+5.5% cost from noise alone).
6. shared_obs=True    Information sharing: each agent sees the whole chain, not only
                      its own echelon. Each still has its own network and decides
                      for itself.

All six switched off (sequential=False, beta=0, group=1, anchor_coef=0,
event_driven=False, shared_obs=False) is close to plain MAPPO.
"""
import copy

import numpy as np
import torch
from torch import nn

from environment import ACTIONS_PER_AGENT, EPISODE_DAYS, OBS_SIZE, SupplyChain

A = ACTIONS_PER_AGENT          # numbers each agent outputs: corrections to s, Q, alpha


# ---- network ----------------------------------------------------------------------
# A small feed-forward network: input -> 64 -> 64 -> output, tanh in between.
# Used for the three actors and for the critic.
def network(inputs, outputs):
    layers = nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(),
                           nn.Linear(64, 64), nn.Tanh(),
                           nn.Linear(64, outputs))
    # Make the last layer almost zero, so a new network outputs ~0 = the tuned rule.
    with torch.no_grad():
        layers[-1].weight *= 0.01            # start close to action 0 (= the anchor rule)
        layers[-1].bias *= 0
    return layers


class EchelonHAPPO:
    name = 'Echelon-HAPPO (ours)'

    # ---- set-up -------------------------------------------------------------------
    # Stores the settings and creates the networks:
    #   3 actors (one per echelon), 1 critic with one output per agent,
    #   and the size of the exploration noise (log_std) for every action number.
    def __init__(self, seed=0, sequential=True, beta=0.25, group=4, anchor_coef=0.5,
                 event_driven=True, shared_obs=True, learning_rate=5e-4, n_envs=16,
                 n_epochs=4, batch_size=720, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                 max_grad_norm=0.5):
        # hyperparameter names follow Stable-Baselines3 where the idea is the same
        self.config = {k: v for k, v in locals().items() if k not in ('self', '__class__')}
        self.event_driven, self.shared_obs = event_driven, shared_obs
        torch.manual_seed(seed)                                   # reproducible networks
        self.seed, self.rng = seed, np.random.default_rng(seed)   # reproducible scenarios
        self.sequential, self.beta, self.group = sequential, beta, group
        self.anchor_coef, self.lr, self.max_grad_norm = anchor_coef, learning_rate, max_grad_norm
        self.n_envs, self.n_epochs, self.batch_size = n_envs, n_epochs, batch_size
        self.gamma, self.gae_lambda, self.clip_range = gamma, gae_lambda, clip_range
        self.best_iteration = 0
        # actor input: the whole chain (shared_obs) or only the agent's own echelon
        self.actors = nn.ModuleList([network((3 if shared_obs else 1) * OBS_SIZE, A) for _ in range(3)])
        self.log_std = nn.Parameter(torch.full((3, A), -1.6))      # exploration noise per agent
        self.critic = network(3 * OBS_SIZE, 3)                      # one value per agent
        self.history = []                                           # (iteration, calibration score)

    # ---- policy ----------------------------------------------------------------
    # How an agent chooses its action: the actor gives the mean action, and during
    # training random noise (normal distribution) is added around it for exploration.
    def _dist(self, i, obs):
        """Action distribution of agent i, from its own part of the observation."""
        own = obs if self.shared_obs else obs[..., i * OBS_SIZE:(i + 1) * OBS_SIZE]
        mean = torch.tanh(self.actors[i](own))           # tanh keeps the mean in [-1, 1]
        return torch.distributions.Normal(mean, self.log_std[i].exp())

    # The 9 action numbers (3 agents x 3) for one observation.
    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        """Action for an observation, as in Stable-Baselines3: returns (action, None).

        deterministic=True gives the mean action (no exploration noise).
        The action is NOT an order quantity; use predict_orders(env) for that.
        """
        with torch.no_grad():
            obs = torch.as_tensor(observation)
            dists = [self._dist(i, obs) for i in range(3)]
            parts = [d.mean if deterministic else d.sample() for d in dists]
            return torch.cat(parts, -1).numpy(), None

    # The actual order quantities for today: action numbers -> order rule -> units.
    def predict_orders(self, env):
        """Today's order quantities for the 3 echelons (used for scoring and evaluation).

        Goes through the event-driven order rule when the model was trained with it,
        so always use this instead of env.orders_from_action(model.predict(...)).
        """
        action, _ = self.predict(env.observe())
        return env.orders_event(action) if self.event_driven else env.orders_from_action(action)

    # ---- learning --------------------------------------------------------------
    # One optimiser step with gradient clipping (limits the size of an update step).
    def _clip_step(self, optimiser, params):
        nn.utils.clip_grad_norm_(params, self.max_grad_norm)
        optimiser.step()

    def learn(self, total_timesteps=200 * 16 * EPISODE_DAYS, eval_fn=None, eval_freq=20):
        """Learn on calibration data; returns self (as in Stable-Baselines3).

        total_timesteps: simulated days in total (default 576,000 = 200 iterations
                         of 16 parallel 180-day episodes, the same budget as the library).
        eval_fn(model) -> cost (lower is better). If given, the policy is scored at
                         iteration 0 (= the anchor rule) and every eval_freq iterations,
                         and the best-scoring actors are kept at the end.
        """
        # -- preparation: sizes, 16 simulated supply chains, one optimiser per network
        copies, gamma, lam, epochs = self.n_envs, self.gamma, self.gae_lambda, self.n_epochs
        iterations = max(1, total_timesteps // (copies * EPISODE_DAYS))
        minibatches = max(1, copies * EPISODE_DAYS // self.batch_size)
        score, score_every = eval_fn, eval_freq
        self.history = []
        assert copies % self.group == 0
        envs = [SupplyChain('Calibration', event_driven=self.event_driven) for _ in range(copies)]
        actor_params = [[*self.actors[i].parameters()] for i in range(3)]
        actor_opt = [torch.optim.Adam(actor_params[i], lr=self.lr) for i in range(3)]
        critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        std_opt = torch.optim.Adam([self.log_std], lr=self.lr)
        all_opts = [*actor_opt, critic_opt, std_opt]

        # -- score the untrained policy (= the tuned rule) as the first "best" version
        best = None
        if score is not None:
            best = (score(self), 0, copy.deepcopy(self.actors.state_dict()))
            self.history.append((0, best[0]))
            print(f'iteration    0   calibration cost/day {best[0]:.4f}  (anchor rule)', flush=True)

        for iteration in range(1, iterations + 1):
            # -- schedules: learning rate falls to 10 %, anchor penalty falls to 0
            progress = (iteration - 1) / iterations
            for opt in all_opts:                                  # learning-rate annealing
                for g in opt.param_groups:
                    g['lr'] = self.lr * (1 - 0.9 * progress)
            anchor_coef = self.anchor_coef * (1 - progress)

            # 1. PLAY: one 180-day episode per copy. Copies in the same group get the
            #    same seed, so they see the same demand window and lead times.
            #    Every day: each agent picks a noisy action, all chains move one day,
            #    and we record what happened.
            scenario = self.rng.integers(2**31, size=copies // self.group)
            obs = torch.as_tensor(np.array(
                [env.reset(seed=int(scenario[c // self.group]))[0] for c, env in enumerate(envs)]))
            all_obs, actions, logps, rewards, chain, masks = [], [], [], [], [], []
            for day in range(EPISODE_DAYS):
                with torch.no_grad():
                    dists = [self._dist(i, obs) for i in range(3)]
                    act = [d.sample() for d in dists]                    # action with noise
                    logp = torch.stack([d.log_prob(a).sum(-1) for d, a in zip(dists, act)], -1)
                    act = torch.cat(act, -1)
                results = [env.step(a) for env, a in zip(envs, act.numpy())]
                total = torch.tensor([r[1] for r in results], dtype=torch.float32)   # chain reward
                own = torch.tensor(np.array([r[4]['echelon_reward'] for r in results]), dtype=torch.float32)
                all_obs.append(obs)
                actions.append(act)
                logps.append(logp)                     # probability of the action (needed for PPO)
                rewards.append((1 - self.beta) * total[:, None] + self.beta * own)   # (copies, 3)
                chain.append(total)
                # mask = 1 if the agent made a decision today (only those days are learned from)
                masks.append(torch.tensor(np.array([r[4]['decided'] for r in results])
                                          if self.event_driven else np.ones((copies, 3), bool)))
                obs = torch.as_tensor(np.array([r[0] for r in results]))

            # 2. JUDGE: how much better or worse than expected was each action?
            #    a) the critic estimates the value of every state
            all_obs = torch.stack(all_obs + [obs])                        # (T+1, C, obs)
            with torch.no_grad():
                values = self.critic(all_obs)                             # (T+1, C, 3)
            #    b) GAE: walk backwards through the days and add up the surprises
            #       (reward + value of next day - value of today), discounted
            advantage = torch.zeros(EPISODE_DAYS, copies, 3)
            running = torch.zeros(copies, 3)
            for t in reversed(range(EPISODE_DAYS)):
                error = rewards[t] + gamma * values[t + 1] - values[t]
                running = error + gamma * lam * running
                advantage[t] = running
            returns = (advantage + values[:-1]).flatten(0, 1)             # critic targets
            #    c) common random numbers: subtract the group mean on the same day,
            #       so the luck of the demand draw cancels out
            if self.group > 1:
                grouped = advantage.view(EPISODE_DAYS, copies // self.group, self.group, 3)
                advantage = (grouped - grouped.mean(2, keepdim=True)).view(EPISODE_DAYS, copies, 3)
            #    d) put all days of all copies in one list and scale the advantages
            #       to mean 0 and std 1, using decision days only
            advantage = advantage.flatten(0, 1)
            mask = torch.stack(masks).flatten(0, 1).float()               # (N, 3): action mattered
            for i in range(3):                                            # normalise on decision days
                m = mask[:, i].bool()
                if m.sum() > 1:
                    advantage[:, i] = (advantage[:, i] - advantage[m, i].mean()) / (advantage[m, i].std() + 1e-8)
            all_obs = all_obs[:-1].flatten(0, 1)
            actions = torch.stack(actions).flatten(0, 1)
            logps = torch.stack(logps).flatten(0, 1)                      # (N, 3)
            n = len(returns)

            # 3. CRITIC: learn to predict the returns better (mean squared error),
            #    a few passes (epochs) over the data in random mini-batches
            for _ in range(epochs):
                for batch in torch.randperm(n).chunk(minibatches):
                    loss = (self.critic(all_obs[batch]) - returns[batch]).pow(2).mean()
                    critic_opt.zero_grad()
                    loss.backward()
                    self._clip_step(critic_opt, self.critic.parameters())

            # 4. ACTORS
            #    PPO loss of agent i: make actions with a positive advantage more likely
            #    and with a negative one less likely. ratio = new / old probability of
            #    the action; clipping to [0.8, 1.2] keeps each update small. The anchor
            #    term pulls the mean action towards 0 (the tuned rule). Only decision
            #    days count (mask).
            def surrogate(i, batch, weight):
                d = self._dist(i, all_obs[batch])
                ratio = (d.log_prob(actions[batch, A * i:A * i + A]).sum(-1) - logps[batch, i]).exp()
                adv = weight[batch] * advantage[batch, i]
                m = mask[batch, i]
                per_sample = (-torch.min(ratio * adv, ratio.clamp(1 - self.clip_range, 1 + self.clip_range) * adv)
                              + anchor_coef * d.mean.pow(2).mean(-1))
                return (per_sample * m).sum() / m.sum().clamp(min=1)

            #    HAPPO: update the agents one after another in a random order. After
            #    each agent, multiply the weight M by how much that agent's action
            #    probabilities changed, so the next agent learns with its teammates'
            #    NEW behaviour in mind. M is limited to [0.2, 5] for stability.
            if self.sequential:
                weight = torch.ones(n)                                    # HAPPO factor M
                for i in self.rng.permutation(3):
                    for _ in range(epochs):
                        for batch in torch.randperm(n).chunk(minibatches):
                            loss = surrogate(i, batch, weight)
                            actor_opt[i].zero_grad()
                            std_opt.zero_grad()
                            loss.backward()
                            self._clip_step(actor_opt[i], actor_params[i])
                            std_opt.step()
                    with torch.no_grad():                                 # update M for the next agent
                        d = self._dist(i, all_obs)
                        ratio = (d.log_prob(actions[:, A * i:A * i + A]).sum(-1) - logps[:, i]).exp()
                        ratio = torch.where(mask[:, i].bool(), ratio, torch.ones_like(ratio))
                        weight = (weight * ratio).clamp(0.2, 5.0)
            #    Ablation variant: update all three agents at the same time (as MAPPO).
            else:
                ones = torch.ones(n)
                for _ in range(epochs):
                    for batch in torch.randperm(n).chunk(minibatches):
                        loss = sum(surrogate(i, batch, ones) for i in range(3))
                        for opt in [*actor_opt, std_opt]:
                            opt.zero_grad()
                        loss.backward()
                        for i in range(3):
                            self._clip_step(actor_opt[i], actor_params[i])
                        std_opt.step()

            # 5. CHECK: every eval_freq iterations, print the training cost and test the
            #    noise-free policy on the whole calibration period; remember the best one
            if iteration % score_every == 0:
                cost = -100 * torch.stack(chain).mean().item()
                line = f'iteration {iteration:4d}   cost index {cost:.2f}'
                if score is not None:
                    s = score(self)
                    self.history.append((iteration, s))
                    line += f'   calibration cost/day {s:.4f}'
                    if s < best[0]:
                        best = (s, iteration, copy.deepcopy(self.actors.state_dict()))
                        line += '  <- best'
                print(line, flush=True)

        # -- end of training: go back to the best version found (may be iteration 0)
        self.best_iteration = iterations
        if best is not None:
            self.actors.load_state_dict(best[2])
            self.best_iteration = best[1]
            print(f'kept iteration {best[1]} (calibration cost/day {best[0]:.4f})', flush=True)
        return self

    # ---- saving and loading -----------------------------------------------------
    # Only the settings, the actors and the noise level are saved: that is all that
    # is needed to make decisions. The critic is only needed for training.
    def save(self, path):
        """Save the settings and the trained actors (all that predict needs)."""
        torch.save({'config': self.config, 'actors': self.actors.state_dict(),
                    'log_std': self.log_std.detach()}, path)

    @classmethod
    def load(cls, path):
        """Rebuild a saved model, as in Stable-Baselines3: model = EchelonHAPPO.load(path)."""
        saved = torch.load(path, weights_only=True)
        model = cls(**saved['config'])
        model.actors.load_state_dict(saved['actors'])
        with torch.no_grad():
            model.log_std.copy_(saved['log_std'])
        return model
"""Multi-agent (decentralised) setup: local observations and the information restriction."""
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO

from src.env.multi_echelon_env import MultiEchelonInvEnv
from src.rl.marl import CommPolicy, DecentralizedPolicy
from src.utils import load_config


@pytest.fixture
def cfg():
    return load_config()


def make_local(cfg, **kw):
    demand = np.random.default_rng(0).poisson(50, 400)
    return MultiEchelonInvEnv(demand, cfg, demand_mean=50, action_mode="order_up_to", obs_mode="local", **kw)


def test_local_obs_api_and_shape(cfg):
    env = make_local(cfg)
    check_env(env, skip_render_check=True)
    assert env.observation_space.shape == (env.n * env.local_dim,)


def test_each_tier_sees_only_orders_it_receives(cfg):
    env = make_local(cfg)
    env.reset(seed=0)
    k = env.k_hist
    for _ in range(10):
        obs, *_ = env.step(env.action_space.sample())
    blocks = obs.reshape(env.n, env.local_dim)
    h = env.get_history()
    hist_slice = slice(6, 6 + k)                     # incoming-order history inside each block
    assert np.allclose(blocks[0, hist_slice] * env.mu, h["demand"][-k:])          # retailer: customer demand
    assert np.allclose(blocks[1, hist_slice] * env.mu, h["orders"][-k:, 0])       # warehouse: retailer orders
    assert np.allclose(blocks[2, hist_slice] * env.mu, h["orders"][-k:, 1])       # factory: warehouse orders
    assert np.isclose(blocks[1, 0] * env.mu, env.on_hand[1])                       # own stock only


def test_actor_i_ignores_other_tiers(cfg):
    """Decentralised execution: tier i's action is unchanged when other tiers' blocks change."""
    env = make_local(cfg)
    model = PPO(DecentralizedPolicy, env, n_steps=64, batch_size=32, device="cpu", seed=0,
                policy_kwargs=dict(n_tiers=env.n, local_dim=env.local_dim))
    pol = model.policy
    with torch.no_grad():                            # make the action heads non-trivial
        for p in pol.action_net.parameters():
            p.normal_()
    obs = torch.as_tensor(np.random.default_rng(1).normal(size=(4, env.n * env.local_dim)), dtype=torch.float32)
    base = pol.get_distribution(obs).distribution.mean
    for i in range(env.n):
        perturbed = obs.clone()
        for j in range(env.n):
            if j != i:
                perturbed[:, j * env.local_dim:(j + 1) * env.local_dim] += 5.0
        out = pol.get_distribution(perturbed).distribution.mean
        assert torch.allclose(out[:, i], base[:, i]), f"tier {i} depends on another tier's observation"


def test_save_load_roundtrip(cfg, tmp_path):
    env = make_local(cfg)
    model = PPO(DecentralizedPolicy, env, n_steps=64, batch_size=32, device="cpu", seed=0,
                policy_kwargs=dict(n_tiers=env.n, local_dim=env.local_dim))
    model.learn(128)
    model.save(tmp_path / "m")
    loaded = PPO.load(tmp_path / "m", device="cpu")
    obs, _ = env.reset(seed=3)
    a1, _ = model.predict(obs, deterministic=True)
    a2, _ = loaded.predict(obs, deterministic=True)
    assert np.allclose(a1, a2)


# ---------------- variant A: attention communication ----------------
def comm_model(env):
    return PPO(CommPolicy, env, n_steps=64, batch_size=32, device="cpu", seed=0,
               policy_kwargs=dict(n_tiers=env.n, local_dim=env.local_dim))


def test_comm_attention_weights_valid(cfg):
    env = make_local(cfg)
    pol = comm_model(env).policy
    obs = torch.as_tensor(np.random.default_rng(2).normal(size=(5, env.n * env.local_dim)), dtype=torch.float32)
    with torch.no_grad():
        pol.get_distribution(obs)
    w = pol.mlp_extractor.last_attn
    assert w.shape == (5, env.n, env.n)
    assert torch.allclose(w.sum(-1), torch.ones(5, env.n), atol=1e-5)       # each agent's attention sums to 1
    assert torch.all(torch.diagonal(w, dim1=1, dim2=2) == 0)                # nobody listens to itself


def test_comm_agents_hear_other_tiers(cfg):
    """With communication, tier i's action does change when another tier's state changes."""
    env = make_local(cfg)
    pol = comm_model(env).policy
    with torch.no_grad():
        for p in pol.action_net.parameters():
            p.normal_()
    obs = torch.as_tensor(np.random.default_rng(1).normal(size=(4, env.n * env.local_dim)), dtype=torch.float32)
    base = pol.get_distribution(obs).distribution.mean
    for i in range(env.n):
        perturbed = obs.clone()
        for j in range(env.n):
            if j != i:
                perturbed[:, j * env.local_dim:(j + 1) * env.local_dim] += 5.0
        out = pol.get_distribution(perturbed).distribution.mean
        assert not torch.allclose(out[:, i], base[:, i]), f"tier {i} receives no message"


def test_comm_save_load_roundtrip(cfg, tmp_path):
    env = make_local(cfg)
    model = comm_model(env)
    model.learn(128)
    model.save(tmp_path / "m")
    loaded = PPO.load(tmp_path / "m", device="cpu")
    obs, _ = env.reset(seed=3)
    assert np.allclose(model.predict(obs, deterministic=True)[0], loaded.predict(obs, deterministic=True)[0])

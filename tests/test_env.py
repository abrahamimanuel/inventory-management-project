import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.baselines.policies import SQ, BaseStock, PassThrough
from src.env.multi_echelon_env import MultiEchelonInvEnv
from src.eval.metrics import run_episode
from src.utils import load_config, override


@pytest.fixture
def cfg():
    return load_config()


def make(cfg, demand=None, **kw):
    demand = np.random.default_rng(0).poisson(50, 400) if demand is None else demand
    return MultiEchelonInvEnv(demand, cfg, demand_mean=50, **kw)


def test_gym_api(cfg):
    check_env(make(cfg), skip_render_check=True)


@pytest.mark.parametrize("policy", [PassThrough(), BaseStock([6, 10, 14]), SQ([4, 8, 12], [3, 5, 7])])
@pytest.mark.parametrize("disruption", [0.0, 0.2])
def test_unit_conservation_and_nonnegativity(cfg, policy, disruption):
    """initial stock + units bought from raw supplier
       == on-hand + in-transit + units delivered to customers, at every step."""
    cfg = override(cfg, **{"env.disruption.prob": disruption})
    env = make(cfg)
    env.reset(seed=1)
    init_total = env.on_hand.sum()
    bought = delivered_cum = demand_cum = 0
    for _ in range(300):
        q = policy.act(env)
        env.step_orders(q)
        bought += env.history["shipped"][-1][-1]
        demand_cum += env.history["demand"][-1]
        delivered_cum = demand_cum - env.backlog[0]
        assert (env.on_hand >= 0).all() and (env.backlog >= 0).all() and (env.pipeline >= 0).all()
        assert init_total + bought == env.on_hand.sum() + env.pipeline.sum() + delivered_cum


def test_hand_computed_cost(cfg):
    """Deterministic 1-day lead times and a 2-day hand-checked trace."""
    cfg = override(cfg, **{
        "env.lead_time": [{"min": 1, "max": 1}] * 3,
        "env.init_inventory_days": [1, 1, 1],   # 10 units each with mu = 10
        "costs.holding": [1, 1, 1], "costs.backlog": [10, 1, 1],
        "costs.fixed_order": [5, 5, 5], "costs.unit_order": [0, 0, 0],
        "costs.fixed_order_ref_demand": None,   # fixed cost exactly as written (no volume scaling)
    })
    env = MultiEchelonInvEnv(np.array([12, 4, 4]), cfg, demand_mean=10, random_start=False, horizon=3)
    env.reset(seed=0)
    # Day 1: retailer has 10, demand 12 -> ships 10, backlog 2.
    # Retailer orders 5: warehouse ships 5 (left 5). Warehouse orders 0. Factory orders 0.
    _, _, _, _, info = env.step_orders([5, 0, 0])
    assert env.on_hand.tolist() == [0, 5, 10] and env.backlog.tolist() == [2, 0, 0]
    # holding 0+5+10 = 15, backlog 10*2 = 20, ordering 5  -> 40
    assert info["cost"] == 40
    # Day 2: 5 arrive at retailer -> serve backlog 2, then demand 4 -> fill 3, backlog 1.
    _, _, _, _, info = env.step_orders([0, 0, 0])
    assert env.on_hand.tolist() == [0, 5, 10] and env.backlog.tolist() == [1, 0, 0]
    assert info["cost"] == 15 + 10
    assert env.history["filled_new"] == [10, 3]


def test_order_up_to_action_mapping(cfg):
    env = make(cfg)
    env.reset(seed=0)
    q = env.action_to_orders(np.array([-1.0, -1.0, -1.0]))
    assert (q == 0).all()                       # target 0 -> no orders
    q = env.action_to_orders(np.array([1.0, 1.0, 1.0]))
    assert np.allclose(q, np.maximum(0, env.max_target - env.inventory_position()))


def test_episode_length_and_reproducibility(cfg):
    env = make(cfg, horizon=100)
    h1 = run_episode(env, BaseStock([6, 10, 14]), seed=7)
    h2 = run_episode(env, BaseStock([6, 10, 14]), seed=7)
    assert len(h1["cost"]) == 100
    assert np.array_equal(h1["cost"], h2["cost"])


def test_domain_randomisation_and_lead_time_obs(cfg):
    cfg = override(cfg, **{"env.randomize": {"lt_spread": [0.5, 2.5], "disruption_prob": [0.0, 0.2]}})
    env = make(cfg, obs_lead_time=True, action_mode="s_S")
    check_env(env, skip_render_check=True)
    spreads, probs = set(), set()
    for s in range(20):
        env.reset(seed=s)
        spreads.add(tuple(env.lt_max)), probs.add(round(env.disrupt_p, 3))
        for _ in range(50):
            _, _, _, _, _ = env.step(env.action_space.sample())
            assert env.pipeline.sum() >= 0 and (env.history["lead_times"][-1] <= env.max_lead + 1).all()
    assert len(spreads) > 1 and len(probs) > 1


def test_fixed_cost_and_order_cap_scale_with_volume(cfg):
    """Fixed order costs are quoted for fixed_order_ref_demand units a day and scale with the
    product's mean demand; the daily order cap never drops below max_order_min_units."""
    cfg = override(cfg, **{"costs.fixed_order": [50, 100, 200], "costs.fixed_order_ref_demand": 100,
                           "env.max_order_mult": [4, 4, 4], "env.max_order_min_units": 10})
    slow = MultiEchelonInvEnv(np.ones(400, dtype=int), cfg, demand_mean=0.8, random_start=False)
    fast = MultiEchelonInvEnv(np.ones(400, dtype=int), cfg, demand_mean=200, random_start=False)
    assert np.allclose(slow.K, [0.4, 0.8, 1.6]) and np.allclose(fast.K, [100, 200, 400])
    assert slow.max_order.tolist() == [10, 10, 10] and fast.max_order.tolist() == [800, 800, 800]

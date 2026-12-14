import numpy as np
import pytest

from lobrl import MarketSim, SimConfig
from lobrl.baselines import AvellanedaStoikov, FixedSpread, LinearSkew, run_policy
from lobrl.env import TEST_SEED_START, EnvConfig, MarketMakingEnv
from lobrl.features import FEATURE_SCALES


def test_simulator_is_deterministic():
    a, b = MarketSim(), MarketSim()
    a.reset(5)
    b.reset(5)
    for _ in range(200):
        ra, rb = a.step(2.0, 2.0, 2), b.step(2.0, 2.0, 2)
        assert (ra.bought_qty, ra.sold_qty, ra.signed_flow) == (rb.bought_qty, rb.sold_qty, rb.signed_flow)
    assert a.mark_to_market == b.mark_to_market


def test_config_is_exposed_and_used():
    cfg = SimConfig()
    cfg.events_per_step = 5
    sim = MarketSim(cfg)
    sim.reset(1)
    before = sim.event_count
    sim.idle()
    assert sim.event_count - before == 5


def test_engine_invariants_hold():
    sim = MarketSim()
    sim.reset(9)
    for _ in range(1000):
        sim.step(1.0, 1.0, 3)
    assert sim.validate() == ""
    assert sim.best_bid < sim.best_ask


def test_observation_and_action_spaces():
    env = MarketMakingEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (2 + len(FEATURE_SCALES),)
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)


def test_action_mapping():
    env = MarketMakingEnv(EnvConfig(min_half_spread=0.5, max_half_spread=8.0, max_skew=6.0))
    assert env.action_to_offsets(np.array([-1.0, 0.0])) == pytest.approx((0.5, 0.5))
    assert env.action_to_offsets(np.array([1.0, 0.0])) == pytest.approx((8.0, 8.0))
    bid, ask = env.action_to_offsets(np.array([0.0, 0.5]))   # positive skew: lean toward selling
    assert bid > ask


def test_episode_length_and_pnl_accounting():
    env = MarketMakingEnv(EnvConfig(episode_steps=50))
    env.reset(options={"session_seed": 3})
    total_reward_unpenalised, steps, done = 0.0, 0, False
    start = env.sim.mark_to_market
    while not done:
        _, _, _, done, info = env.step_offsets(2.0, 2.0)
        steps += 1
    assert steps == 50
    # Final PnL = mark-to-market change minus the cost of flattening.
    assert info["pnl"] == pytest.approx(env.sim.mark_to_market - start - env.liquidation_cost())


def test_inventory_limit_stops_quoting_one_side():
    env = MarketMakingEnv(EnvConfig(max_inventory=3, episode_steps=400))
    env.reset(options={"session_seed": 4})
    max_inv = 0
    for _ in range(400):
        # Quote aggressively on the bid only, to build a long position.
        env.step_offsets(0.5, 50.0)
        max_inv = max(max_inv, env.sim.inventory)
    # The last bid can fill up to quote_size beyond the limit before it is pulled.
    assert max_inv <= 3 + env.cfg.quote_size


@pytest.mark.parametrize("policy", [FixedSpread(2.0), LinearSkew(2.0, 0.1), AvellanedaStoikov(0.001, 0.5, 4.0)])
def test_baselines_run(policy):
    env = MarketMakingEnv(EnvConfig(episode_steps=100))
    r = run_policy(env, policy, TEST_SEED_START)
    assert r["fills"] > 0
    assert np.isfinite(r["pnl"])


def test_inventory_skew_reduces_inventory():
    env = MarketMakingEnv()
    seeds = [TEST_SEED_START + i for i in range(5)]
    flat = np.mean([run_policy(env, FixedSpread(2.0), s)["mean_abs_inventory"] for s in seeds])
    skew = np.mean([run_policy(env, LinearSkew(2.0, 0.2), s)["mean_abs_inventory"] for s in seeds])
    assert skew < flat

"""Gymnasium environment: one market maker quoting into the C++ simulator.

Each step the agent chooses two numbers:
  * half_spread: how far from the mid it quotes (wider = safer, fewer fills)
  * skew: shifts both quotes down (positive) or up (negative). A market maker
    that is long wants to sell, so it moves both quotes down: its ask becomes
    more attractive and its bid less attractive.

  bid = mid - (half_spread + skew)        ask = mid + (half_spread - skew)

Reward per step = change in mark-to-market PnL - inventory_penalty * inventory^2.
The penalty is the usual way to tell the agent that holding a big position is
risky even when it happens to make money.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ._core import MarketSim, SimConfig
from .features import FEATURE_SCALES, FeatureTracker

TEST_SEED_START = 1_000_000   # held-out sessions: never used for training or tuning
TUNE_SEED_START = 500_000     # sessions used to tune the baselines' parameters


@dataclass
class EnvConfig:
    episode_steps: int = 400          # agent decisions per session (x20 background events)
    quote_size: int = 2               # lots per quote
    max_inventory: int = 40           # stop quoting the side that would grow the position
    inventory_penalty: float = 0.02   # phi in the reward
    min_half_spread: float = 0.5      # ticks
    max_half_spread: float = 8.0      # ticks
    max_skew: float = 6.0             # ticks
    reward_scale: float = 0.1         # keeps rewards O(1) for the neural nets


class MarketMakingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None, sim_config: SimConfig | None = None,
                 seed_low: int = 0, seed_high: int = TUNE_SEED_START):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.sim = MarketSim(sim_config or SimConfig())
        self.tracker = FeatureTracker()
        self.seed_low, self.seed_high = seed_low, seed_high

        n_obs = 2 + len(FEATURE_SCALES)   # inventory, time left, market features
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self.t = 0
        self.prev_mtm = 0.0
        self.fills = 0
        self.session_seed: int | None = None

    # -- helpers -------------------------------------------------------------
    def action_to_offsets(self, action: np.ndarray) -> tuple[float, float]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        c = self.cfg
        half = c.min_half_spread + (a[0] + 1.0) / 2.0 * (c.max_half_spread - c.min_half_spread)
        skew = a[1] * c.max_skew
        return half + skew, half - skew

    def _obs(self) -> np.ndarray:
        market = self.tracker.market_features(self.sim) / FEATURE_SCALES
        own = np.array([self.sim.inventory / self.cfg.max_inventory,
                        1.0 - self.t / self.cfg.episode_steps])
        return np.clip(np.concatenate([own, market]), -5.0, 5.0).astype(np.float32)

    def liquidation_cost(self) -> float:
        """Cost of flattening the leftover position at the end: cross half the spread."""
        return abs(self.sim.inventory) * self.sim.spread / 2.0

    # -- gym API -------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "session_seed" in options:
            self.session_seed = int(options["session_seed"])
        else:
            self.session_seed = int(self.np_random.integers(self.seed_low, self.seed_high))
        self.sim.reset(self.session_seed)
        self.tracker.reset(self.sim)
        self.t = 0
        self.prev_mtm = self.sim.mark_to_market
        self.fills = 0
        return self._obs(), {"session_seed": self.session_seed}

    def step(self, action):
        bid_off, ask_off = self.action_to_offsets(action)
        return self.step_offsets(bid_off, ask_off)

    def step_offsets(self, bid_offset: float, ask_offset: float):
        """Quote at explicit offsets from the mid (used by the baselines)."""
        c = self.cfg
        inv = self.sim.inventory
        r = self.sim.step(float(bid_offset), float(ask_offset), c.quote_size,
                          quote_bid=inv < c.max_inventory, quote_ask=inv > -c.max_inventory)
        self.tracker.update(self.sim, r)
        self.t += 1
        self.fills += r.bought_qty + r.sold_qty

        mtm = self.sim.mark_to_market
        pnl_change = mtm - self.prev_mtm
        self.prev_mtm = mtm
        terminal = self.t >= c.episode_steps
        if terminal:
            pnl_change -= self.liquidation_cost()

        inv = self.sim.inventory
        reward = (pnl_change - c.inventory_penalty * inv * inv) * c.reward_scale
        info = {
            "pnl": mtm - (self.liquidation_cost() if terminal else 0.0),
            "inventory": inv,
            "fills": self.fills,
            "mid": self.sim.mid,
        }
        return self._obs(), float(reward), False, terminal, info

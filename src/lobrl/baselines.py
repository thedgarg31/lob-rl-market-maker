"""Hand-written market-making strategies to compare the RL agent against.

A policy here is any object with `offsets(env) -> (bid_offset, ask_offset)`.

1. FixedSpread: quote `half` ticks either side of the mid, never skew.
2. LinearSkew: same, but shift both quotes against the position: when long,
   move quotes down to sell more and buy less.
3. AvellanedaStoikov: the classic optimal market-making formula from
   Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book".

   reservation price  r = mid - q * gamma * sigma^2 * tau
   total spread       d = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)

   q = inventory, tau = time left, sigma^2 = mid variance per step,
   gamma = risk aversion, k = how fast fill probability decays with distance.
   Quotes are r - d/2 and r + d/2.

Each baseline's parameters are grid-searched on separate tuning sessions
(TUNE_SEED_START...), never on the test sessions.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .env import TUNE_SEED_START, MarketMakingEnv


@dataclass
class FixedSpread:
    half: float = 2.0

    name = "Fixed spread"

    def offsets(self, env: MarketMakingEnv) -> tuple[float, float]:
        return self.half, self.half


@dataclass
class LinearSkew:
    half: float = 2.0
    skew_per_lot: float = 0.1

    name = "Linear inventory skew"

    def offsets(self, env: MarketMakingEnv) -> tuple[float, float]:
        skew = self.skew_per_lot * env.sim.inventory
        return self.half + skew, self.half - skew


@dataclass
class AvellanedaStoikov:
    gamma: float = 0.01
    k: float = 0.5
    sigma2: float = 4.0   # mid variance per step, measured by estimate_sigma2()

    name = "Avellaneda-Stoikov"

    def offsets(self, env: MarketMakingEnv) -> tuple[float, float]:
        tau = env.cfg.episode_steps - env.t
        q = env.sim.inventory
        shift = q * self.gamma * self.sigma2 * tau                   # mid - reservation price
        spread = self.gamma * self.sigma2 * tau + (2.0 / self.gamma) * math.log1p(self.gamma / self.k)
        half = spread / 2.0
        return half + shift, half - shift


def estimate_sigma2(env: MarketMakingEnv, sessions: int = 10, steps: int = 400) -> float:
    """Variance of the mid change per step, from tuning sessions with no agent."""
    diffs = []
    for i in range(sessions):
        env.reset(options={"session_seed": TUNE_SEED_START + 900 + i})
        prev = env.sim.mid
        for _ in range(steps):
            env.sim.idle()
            diffs.append(env.sim.mid - prev)
            prev = env.sim.mid
    return float(np.var(diffs))


def run_policy(env: MarketMakingEnv, policy, session_seed: int, record: bool = False) -> dict:
    """Play one full session and return its statistics."""
    env.reset(options={"session_seed": session_seed})
    pnl_path, inv_path = [], []
    info = {}
    done = False
    while not done:
        if hasattr(policy, "offsets"):
            bid, ask = policy.offsets(env)
            _, _, _, done, info = env.step_offsets(bid, ask)
        else:                                   # an RL policy: obs -> action
            obs = env._obs()
            action = policy(obs)
            _, _, _, done, info = env.step(action)
        if record:
            pnl_path.append(env.sim.mark_to_market)
            inv_path.append(env.sim.inventory)
        else:
            inv_path.append(env.sim.inventory)
    inv = np.abs(np.array(inv_path))
    out = {
        "seed": session_seed,
        "pnl": float(info["pnl"]),
        "fills": int(info["fills"]),
        "final_inventory": int(info["inventory"]),
        "mean_abs_inventory": float(inv.mean()),
        "max_abs_inventory": int(inv.max()),
    }
    if record:
        out["pnl_path"] = pnl_path
        out["inventory_path"] = inv_path
    return out


def score(results: list[dict], risk_aversion: float = 0.5) -> float:
    """Tuning objective: mean PnL minus a penalty on its standard deviation."""
    pnl = np.array([r["pnl"] for r in results])
    return float(pnl.mean() - risk_aversion * pnl.std())


def tune(env: MarketMakingEnv, make_policy, grid: dict, sessions: int = 20) -> tuple[object, float]:
    """Grid-search a baseline's parameters on the tuning sessions."""
    seeds = [TUNE_SEED_START + i for i in range(sessions)]
    best, best_score = None, -math.inf
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        policy = make_policy(**dict(zip(keys, values)))
        s = score([run_policy(env, policy, sd) for sd in seeds])
        if s > best_score:
            best, best_score = policy, s
    return best, best_score


def tuned_baselines(env: MarketMakingEnv, sessions: int = 20) -> dict[str, object]:
    sigma2 = estimate_sigma2(env)
    fixed, _ = tune(env, FixedSpread, {"half": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]}, sessions)
    skew, _ = tune(env, LinearSkew, {"half": [1.5, 2.0, 2.5, 3.0, 4.0],
                                     "skew_per_lot": [0.02, 0.05, 0.1, 0.2, 0.3]}, sessions)
    asg, _ = tune(env, lambda gamma, k: AvellanedaStoikov(gamma, k, sigma2),
                  {"gamma": [0.0001, 0.0003, 0.001, 0.003], "k": [0.3, 0.5, 1.0, 2.0]}, sessions)
    return {"fixed": fixed, "skew": skew, "as": asg}

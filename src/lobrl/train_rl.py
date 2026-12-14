"""Train a Soft Actor-Critic (SAC) market maker with Stable-Baselines3.

SAC is an off-policy actor-critic algorithm for continuous actions. It learns:
  * two Q-networks ("critics") that estimate the value of an action in a state,
  * a policy network ("actor") that outputs a Gaussian over actions,
and it maximises reward *plus* the policy's entropy, which keeps it exploring.

Training sessions are drawn at random from seeds [0, TUNE_SEED_START); the
test sessions (>= TEST_SEED_START) are never seen during training.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .env import EnvConfig, MarketMakingEnv


class EpisodeLogger:
    """Collects (timestep, episode reward, episode PnL) as training goes."""

    def __init__(self):
        self.rows: list[dict] = []

    def callback(self):
        from stable_baselines3.common.callbacks import BaseCallback

        logger = self

        class _CB(BaseCallback):
            def _on_step(self) -> bool:
                for info, done in zip(self.locals["infos"], self.locals["dones"]):
                    if done and "episode" in info:
                        logger.rows.append({"timestep": self.num_timesteps,
                                            "episode_reward": float(info["episode"]["r"]),
                                            "pnl": float(info.get("pnl", np.nan))})
                return True
        return _CB()


def train(timesteps: int = 150_000, seed: int = 0, out_dir: str | Path = "results",
          env_config: EnvConfig | None = None):
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(2)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = Monitor(MarketMakingEnv(env_config))
    env.reset(seed=seed)
    model = SAC(
        "MlpPolicy", env, seed=seed, verbose=0,
        learning_rate=3e-4, buffer_size=200_000, batch_size=256,
        learning_starts=5_000, gamma=0.99, tau=0.005,
        policy_kwargs={"net_arch": [128, 128]},
    )
    log = EpisodeLogger()
    model.learn(total_timesteps=timesteps, callback=log.callback())
    model.save(out / "sac_market_maker")

    with open(out / "training_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestep", "episode_reward", "pnl"])
        w.writeheader()
        w.writerows(log.rows)
    return model, log.rows


def load_policy(path: str | Path):
    from stable_baselines3 import SAC
    model = SAC.load(path, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]

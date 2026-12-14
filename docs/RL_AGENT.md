# The RL agent (`src/lobrl/train_rl.py`)

## Algorithm: Soft Actor-Critic (SAC)

SAC (Haarnoja et al., 2018) is an off-policy actor-critic method for
continuous actions, which suits "how wide, how much skew".

* **Critics**: two Q-networks estimate the value of taking an action in a state.
  Using the minimum of the two reduces over-estimation.
* **Actor**: outputs a Gaussian over actions, squashed by tanh into [-1, 1].
* **Entropy bonus**: SAC maximises reward + α·entropy. The temperature α is
  tuned automatically. This keeps the agent exploring instead of collapsing
  early onto one quote width.
* **Replay buffer**: past transitions are reused many times (off-policy), which
  makes SAC sample-efficient.

## Settings

| Setting | Value |
|---|---|
| Library | Stable-Baselines3 |
| Networks | 2 × 128 hidden units, for actor and critics |
| Timesteps | 150,000 (375 sessions) |
| Learning rate | 3e-4 |
| Batch / buffer | 256 / 200,000 |
| Discount γ | 0.99 |
| Warm-up | 5,000 random steps before learning |

## Evaluation

The trained policy is run **deterministically** (the mean action, with no
sampling) on the same 50 held-out sessions as the baselines. The training
curve is saved to `results/training_curve.csv` and `.png`.

## Honest limitations

* One training seed. RL results vary between seeds, and a stronger claim would
  need 5+ seeds with confidence intervals.
* A synthetic market. The agent may exploit regularities of this simulator
  that real markets do not have.
* No latency, fees or rebates are modelled.
